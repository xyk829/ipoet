import torch
import uuid
import numpy as np
from tqdm import tqdm

from verl import DataProto
from verl.trainer.ppo.ray_trainer import RayPPOTrainer
from verl.trainer.ppo.reward import extract_reward
from verl.trainer.ppo.utils import Role, WorkerType, need_critic, need_reference_policy, need_reward_model
from verl.utils.debug import marked_timer
from verl.trainer.ppo.ray_trainer import compute_advantage
from verl.utils.metric import reduce_metrics
from verl.trainer.ppo.metric_utils import compute_data_metrics, compute_timing_metrics, compute_throughout_metrics, compute_variance_proxy_metrics
from verl.utils.tracking import Tracking
from omegaconf import OmegaConf
from verl.utils.rollout_skip import RolloutSkip

class RayCoTrainer(RayPPOTrainer):
    
    def _compute_confidence(self, batch: DataProto) -> DataProto:
        if self.use_legacy_worker_impl == "disable":
            raise NotImplementedError("Co-training currently supports the standard worker implementation.")
        else:
            values_tensor = self.critic_wg.compute_values(batch)
            
            if isinstance(values_tensor, DataProto):
                return values_tensor
            else:
                from verl.utils import tensordict_utils as tu
                values_td = tu.get_tensordict({"values": values_tensor.float()})
                return DataProto.from_tensordict(values_td)

    def _update_verifier(self, batch: DataProto) -> DataProto:
        if self.use_legacy_worker_impl == "disable":
            raise NotImplementedError("Co-training currently supports the standard worker implementation.")
        else:
            verifier_output = self.critic_wg.update_critic(batch)
        return verifier_output

    def fit(self):
        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        self.global_steps = 0

        self._load_checkpoint()
        self.checkpoint_manager.update_weights(self.global_steps)

        current_epoch = self.global_steps // len(self.train_dataloader)

        if self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            assert val_metrics, f"{val_metrics=}"
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        if self.config.actor_rollout_ref.rollout.get("skip_rollout", False):
            rollout_skip = RolloutSkip(self.config, self.async_rollout_manager)
            rollout_skip.wrap_generate_sequences()

        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Training Progress")

        self.global_steps += 1
        last_val_metrics = None
        self.max_steps_duration = 0

        prev_step_profile = False
        curr_step_profile = (
            self.global_steps in self.config.global_profiler.steps
            if self.config.global_profiler.steps is not None
            else False
        )
        next_step_profile = False

        for epoch in range(current_epoch, self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                if hasattr(self.actor_rollout_wg, "async_calls_finalize_fn_exec"):
                    self.actor_rollout_wg.async_calls_finalize_fn_exec(blocking=False)
                metrics = {}
                timing_raw = {}

                with marked_timer("start_profile", timing_raw):
                    self._start_profiling(
                        not prev_step_profile and curr_step_profile
                        if self.config.global_profiler.profile_continuous_steps
                        else curr_step_profile
                    )
                batch: DataProto = DataProto.from_single_dict(batch_dict)
                batch.meta_info["temperature"] = self.config.actor_rollout_ref.rollout.temperature

                batch.non_tensor_batch["uid"] = np.array(
                    [str(uuid.uuid4()) for _ in range(len(batch.batch))], dtype=object
                )

                gen_batch = self._get_gen_batch(batch)

                gen_batch.meta_info["global_steps"] = self.global_steps
                gen_batch_output = gen_batch.repeat(
                    repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True
                )

                is_last_step = self.global_steps >= self.total_training_steps
                with marked_timer("step", timing_raw):
                    with marked_timer("gen", timing_raw, color="red"):
                        if curr_step_profile:
                            self.async_rollout_manager.start_profile()
                        gen_batch_output = self.async_rollout_manager.generate_sequences(gen_batch_output)
                        self.checkpoint_manager.sleep_replicas()
                        if curr_step_profile:
                            self.async_rollout_manager.stop_profile()

                        timing_raw.update(gen_batch_output.meta_info["timing"])
                        gen_batch_output.meta_info.pop("timing", None)

                    batch = batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)
                    batch = batch.union(gen_batch_output)

                    if "response_mask" not in batch.batch.keys():
                        from verl.trainer.ppo.ray_trainer import compute_response_mask
                        batch.batch["response_mask"] = compute_response_mask(batch)
                    if self.config.trainer.balance_batch:
                        self._balance_batch(batch, metrics=metrics)

                    batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()
                    images_seqlens_all = []
                    for multi_modal_input in batch.non_tensor_batch["multi_modal_inputs"]:
                        if "image_grid_thw" not in multi_modal_input.keys():
                            continue
                        images_seqlens_all.extend(multi_modal_input["images_seqlens"].tolist())
                    batch.meta_info["images_seqlens"] = images_seqlens_all
                    with marked_timer("reward", timing_raw, color="yellow"):
                        if self.use_rm and "rm_scores" not in batch.batch.keys():
                            batch_reward = self._compute_reward_colocate(batch)
                            batch = batch.union(batch_reward)

                        reward_tensor, reward_extra_infos_dict = extract_reward(batch)
                        
                        assert "correctness" in reward_extra_infos_dict, "reward_extra_infos_dict must contain 'correctness' for co-evolution training."
                        correctness_list = reward_extra_infos_dict["correctness"]
                        correctness_scalar = torch.tensor(correctness_list, dtype=torch.bfloat16, device=reward_tensor.device)
                        batch.batch["correctness"] = correctness_scalar
                        assert "reward/format" in reward_extra_infos_dict, "reward_extra_infos_dict must contain 'reward/format' for co-evolution training."
                        format_score_list = reward_extra_infos_dict["reward/format"]
                        format_score = torch.tensor(format_score_list, dtype=torch.bfloat16, device=reward_tensor.device)
                        batch.batch["format_score"] = format_score
                        
                    rollout_corr_config = self.config.algorithm.get("rollout_correction", None)
                    bypass_recomputing_logprobs = rollout_corr_config and rollout_corr_config.get("bypass_mode", False)
                    if bypass_recomputing_logprobs:
                        from verl.trainer.ppo.rollout_corr_helper import apply_bypass_mode
                        apply_bypass_mode(
                            batch=batch,
                            rollout_corr_config=rollout_corr_config,
                            policy_loss_config=self.config.actor_rollout_ref.actor.policy_loss,
                        )
                    else:
                        with marked_timer("old_log_prob", timing_raw, color="blue"):
                            old_log_prob, old_log_prob_mfu = self._compute_old_log_prob(batch)
                            from verl.trainer.ppo.core_algos import agg_loss
                            entropys = old_log_prob.batch["entropys"]
                            response_masks = batch.batch["response_mask"]
                            actor_config = self.config.actor_rollout_ref.actor
                            entropy_agg = agg_loss(
                                loss_mat=entropys,
                                loss_mask=response_masks,
                                loss_agg_mode=actor_config.loss_agg_mode,
                                loss_scale_factor=actor_config.loss_scale_factor,
                            )
                            old_log_prob_metrics = {
                                "actor/entropy": entropy_agg.detach().item(),
                                "perf/mfu/actor_infer": old_log_prob_mfu,
                            }
                            metrics.update(old_log_prob_metrics)
                            old_log_prob.batch.pop("entropys")
                            if "routed_experts" in batch.batch and "routed_experts" in old_log_prob.batch:
                                router_mode = getattr(
                                    self.config.actor_rollout_ref.actor.router_replay, "mode", "disabled"
                                )
                                if router_mode == "R2":
                                    batch.batch.pop("routed_experts")
                                else:
                                    old_log_prob.batch.pop("routed_experts")
                            batch = batch.union(old_log_prob)
                    assert "old_log_probs" in batch.batch, f'"old_log_prob" not in {batch.batch.keys()=}'

                    if self.use_reference_policy:
                        with marked_timer(str(Role.RefPolicy), timing_raw, color="olive"):
                            ref_log_prob = self._compute_ref_log_prob(batch)
                            batch = batch.union(ref_log_prob)

                    
                    if self.use_critic:
                        with marked_timer("confidence", timing_raw, color="cyan"):
                            confidences = self._compute_confidence(batch)
                            batch = batch.union(confidences)

                    with marked_timer("adv", timing_raw, color="brown"):
                        confidence_tensor = batch.batch["values"]
                        correctness_scalar = batch.batch["correctness"]
                        clipped_confidence_tensor = torch.clamp(confidence_tensor, min=0.0, max=1.0)
                        format_score = batch.batch["format_score"]
                        brier_reward = (1.0 - (clipped_confidence_tensor - correctness_scalar) ** 2) * format_score
                        total_base_reward_scalar = reward_tensor.sum(dim=-1)
                        final_actor_reward_scalar = total_base_reward_scalar + 0.5 * brier_reward
                        
                        
                        metrics["actor_reward/total_reward"] = total_base_reward_scalar.mean().item()
                        metrics["actor_reward/brier_reward"] = brier_reward.mean().item()
                        metrics["actor_reward/final_reward"] = final_actor_reward_scalar.mean().item()

                        if reward_extra_infos_dict:
                            if "reward/format" in reward_extra_infos_dict:
                                metrics["actor_reward/format"] = np.mean(reward_extra_infos_dict["reward/format"])
                            if "reward/accuracy" in reward_extra_infos_dict:
                                metrics["actor_reward/accuracy"] = np.mean(reward_extra_infos_dict["reward/accuracy"])
                            if "correctness" in reward_extra_infos_dict:
                                metrics["actor_reward/correctness"] = np.mean(reward_extra_infos_dict["correctness"])
                        
                        response_lengths = batch.batch["response_mask"].sum(dim=-1).float()
                        metrics["actor_reward/completion_length"] = response_lengths.mean().item()
                        metrics["actor_reward/completion_length_max"] = response_lengths.max().item()
                        
                        final_actor_reward_tensor = torch.zeros_like(reward_tensor)
                        response_lengths = batch.batch["response_mask"].sum(dim=-1).long()
                        last_token_indices = (response_lengths - 1).clamp(min=0)
                        final_actor_reward_tensor.scatter_(
                            1,
                            last_token_indices.unsqueeze(-1),
                            final_actor_reward_scalar.unsqueeze(-1)
                        )
                        
                        batch.batch["token_level_scores"] = final_actor_reward_tensor

                        if reward_extra_infos_dict:
                            batch.non_tensor_batch.update({k: np.array(v) for k, v in reward_extra_infos_dict.items()})

                        if self.config.algorithm.use_kl_in_reward:
                            from verl.trainer.ppo.ray_trainer import apply_kl_penalty
                            batch, kl_metrics = apply_kl_penalty(
                                batch, kl_ctrl=self.kl_ctrl_in_reward, kl_penalty=self.config.algorithm.kl_penalty
                            )
                            metrics.update(kl_metrics)
                        else:
                            batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]

                        norm_adv_by_std_in_grpo = self.config.algorithm.get(
                            "norm_adv_by_std_in_grpo", True
                        )

                        batch = compute_advantage(
                            batch,
                            adv_estimator=self.config.algorithm.adv_estimator,
                            gamma=self.config.algorithm.gamma,
                            lam=self.config.algorithm.lam,
                            num_repeat=self.config.actor_rollout_ref.rollout.n,
                            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                            config=self.config.algorithm,
                        )

                    if self.config.trainer.critic_warmup <= self.global_steps:
                        with marked_timer("update_actor", timing_raw, color="red"):
                            actor_output = self._update_actor(batch)

                        from verl.utils.checkpoint.checkpoint_manager import should_save_ckpt_esi
                        esi_close_to_expiration = should_save_ckpt_esi(
                            max_steps_duration=self.max_steps_duration,
                            redundant_time=self.config.trainer.esi_redundant_time,
                        )
                        if self.config.trainer.save_freq > 0 and (
                            is_last_step
                            or self.global_steps % self.config.trainer.save_freq == 0
                            or esi_close_to_expiration
                        ):
                            with marked_timer("save_checkpoint", timing_raw, color="green"):
                                self._save_checkpoint()

                        with marked_timer("update_weights", timing_raw, color="red"):
                            self.checkpoint_manager.update_weights(self.global_steps)

                        actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                        metrics.update(actor_output_metrics)

                    rollout_data_dir = self.config.trainer.get("rollout_data_dir", None)
                    if rollout_data_dir:
                        self._log_rollout_data(batch, reward_extra_infos_dict, timing_raw, rollout_data_dir)

                if self.config.trainer.test_freq > 0 and (
                    is_last_step or self.global_steps % self.config.trainer.test_freq == 0
                ):
                    with marked_timer("testing", timing_raw, color="green"):
                        val_metrics: dict = self._validate()
                        if is_last_step:
                            last_val_metrics = val_metrics
                    metrics.update(val_metrics)

                with marked_timer("stop_profile", timing_raw):
                    next_step_profile = (
                        self.global_steps + 1 in self.config.global_profiler.steps
                        if self.config.global_profiler.steps is not None
                        else False
                    )
                    self._stop_profiling(
                        curr_step_profile and not next_step_profile
                        if self.config.global_profiler.profile_continuous_steps
                        else curr_step_profile
                    )
                    prev_step_profile = curr_step_profile
                    curr_step_profile = next_step_profile

                steps_duration = timing_raw["step"]
                self.max_steps_duration = max(self.max_steps_duration, steps_duration)

                metrics.update(
                    {
                        "training/global_step": self.global_steps,
                        "training/epoch": epoch,
                    }
                )
                metrics.update(compute_data_metrics(batch=batch, use_critic=False))
                if self.use_critic and "values" in batch.batch:
                    conf_values = batch.batch["values"]
                    metrics.update({
                        "critic/confidence/mean": conf_values.mean().item(),
                        "critic/confidence/max": conf_values.max().item(),
                        "critic/confidence/min": conf_values.min().item(),
                    })
                
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                n_gpus = self.resource_pool_manager.get_n_gpus()
                metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))
                gradient_norm = metrics.get("actor/grad_norm", None)
                metrics.update(compute_variance_proxy_metrics(batch=batch, gradient_norm=gradient_norm))

                from verl.experimental.dataset.sampler import AbstractCurriculumSampler
                if isinstance(self.train_dataloader.sampler, AbstractCurriculumSampler):
                    self.train_dataloader.sampler.update(batch=batch)

                logger.log(data=metrics, step=self.global_steps)
                progress_bar.update(1)
                self.global_steps += 1

                if is_last_step:
                    if hasattr(self.actor_rollout_wg, "async_calls_finalize_fn_exec"):
                        self.actor_rollout_wg.async_calls_finalize_fn_exec(blocking=True)
                    progress_bar.close()
                    
                    import wandb
                    if wandb.run is not None:
                        wandb.finish()
                        
                    return