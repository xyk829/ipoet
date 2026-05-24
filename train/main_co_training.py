main_ppoimport torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer
import ray
import hydra

import verl.trainer.main_ppo as main_ppo
from dp_verifier import DataParallelVerifier
from ray_co_trainer import RayCoTrainer
from verl.workers.fsdp_workers import CriticWorker
from torch.distributed.fsdp import MixedPrecision
from verl.utils.fsdp_utils import get_fsdp_wrap_policy
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

class LlamaForSequenceClassification(nn.Module):
    def __init__(self, model_config, base_model_path):
        super().__init__()
        self.model_dtype = torch.bfloat16
        
        self.backbone = AutoModel.from_pretrained(
            base_model_path,
            torch_dtype=self.model_dtype,
            trust_remote_code=True,
            attn_implementation="flash_attention_2"
        )
        if self.backbone.config.pad_token_id is None:
            self.backbone.config.pad_token_id = self.backbone.config.eos_token_id
            
        if model_config.get("enable_gradient_checkpointing", True):
            self.backbone.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}    
            )
            
        self.classifier = nn.Linear(self.backbone.config.hidden_size, 1).to(self.model_dtype)
        
        self.config = self.backbone.config
        
        import os
        from safetensors.torch import load_file
        
        safetensors_path = os.path.join(model_config.path, "model.safetensors")
        bin_path = os.path.join(model_config.path, "pytorch_model.bin")
        
        state_dict_to_load = None
        
        if os.path.exists(safetensors_path):
            state_dict_to_load = load_file(safetensors_path)
        elif os.path.exists(bin_path):
            state_dict_to_load = torch.load(bin_path, map_location="cpu")
            
        if state_dict_to_load is not None:
            try:
                self.load_state_dict(state_dict_to_load, strict=True)
            except RuntimeError as e:
                print("-" * 50)
                print(e)
                print("-" * 50)
                raise e
        else:
            print(f"\n[WARN]")
        
    def forward(self, input_ids, attention_mask=None, labels=None):
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True
        )
        
        last_hidden_state = outputs.last_hidden_state
        batch_size = last_hidden_state.shape[0]
        seq_len = last_hidden_state.shape[1]
        
        position_indices = torch.arange(seq_len, device=last_hidden_state.device).unsqueeze(0).expand(batch_size, -1)
        valid_indices = position_indices * attention_mask.long()
        seq_lengths = valid_indices.argmax(dim=1)
        sequence_output = last_hidden_state[torch.arange(batch_size, device=last_hidden_state.device), seq_lengths]
        
        logits = self.classifier(sequence_output)
        
        loss = None
        if labels is not None:
            loss = nn.MSELoss()(logits.view(-1).float(), labels.view(-1).float())

        return {'loss': loss, 'logits': logits}
    
    def can_generate(self):
        return False
    
    def save_pretrained(self, save_directory, state_dict=None, **kwargs):
        import os
        from safetensors.torch import save_file
        
        os.makedirs(save_directory, exist_ok=True)
        
        self.config.save_pretrained(save_directory)
        
        if state_dict is None:
            state_dict = self.state_dict()
            
        save_file(state_dict, os.path.join(save_directory, "model.safetensors"))

class MyVerifierWorker(CriticWorker):    
    def _build_critic_model_optimizer(self, config):
        critic_module = LlamaForSequenceClassification(config.model)
        critic_module.to(torch.cuda.current_device())
        
        critic_module.eval()
        for param in critic_module.parameters():
            param.requires_grad = False
            
        mixed_precision = MixedPrecision(
            param_dtype=torch.bfloat16, 
            reduce_dtype=torch.float32, 
            buffer_dtype=torch.float32
        )
        wrap_policy = get_fsdp_wrap_policy(critic_module.backbone)
        
        critic_module = FSDP(
            critic_module, 
            auto_wrap_policy=wrap_policy, 
            mixed_precision=mixed_precision,
            device_id=torch.cuda.current_device(), 
            sync_module_states=True, 
            use_orig_params=True,
            device_mesh=self.device_mesh
        )
        
        critic_optimizer = torch.optim.AdamW(
            critic_module.parameters(), 
            lr=config.optim.lr,
        )
        
        from torch.optim.lr_scheduler import ConstantLR
        critic_lr_scheduler = ConstantLR(critic_optimizer, factor=1.0)
        
        return critic_module, critic_optimizer, critic_lr_scheduler

    from verl.single_controller.base.decorator import Dispatch, register
    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        self.critic_module, self.critic_optimizer, self.critic_lr_scheduler = self._build_critic_model_optimizer(self.config)

        if self._is_offload_param:
            from verl.utils.fsdp_utils import offload_fsdp_model_to_cpu
            offload_fsdp_model_to_cpu(self.critic_module)
        if self._is_offload_optimizer:
            from verl.utils.fsdp_utils import offload_fsdp_optimizer
            offload_fsdp_optimizer(optimizer=self.critic_optimizer)

        self.tokenizer = AutoTokenizer.from_pretrained(self.config.model.path, trust_remote_code=True)

        self.critic = DataParallelVerifier(
            config=self.config, 
            critic_module=self.critic_module, 
            critic_optimizer=self.critic_optimizer,
            tokenizer=self.tokenizer
        )
        
        from verl.utils.checkpoint.fsdp_checkpoint_manager import FSDPCheckpointManager
        self.checkpoint_manager = FSDPCheckpointManager(
            model=self.critic_module,
            optimizer=self.critic_optimizer,
            lr_scheduler=self.critic_lr_scheduler,
            processing_class=None,
            checkpoint_config=self.config.checkpoint
        )
        
        from verl.utils.flops_counter import FlopsCounter
        self.flops_counter = FlopsCounter(self.critic_module.config)

class CustomTaskRunner(main_ppo.TaskRunner):
    def add_critic_worker(self, config):
        from verl.trainer.ppo.ray_trainer import Role
        self.role_worker_mapping[Role.Critic] = ray.remote(MyVerifierWorker)
        self.mapping[Role.Critic] = "global_pool"

    def run(self, config):
        import verl.trainer.main_ppo as main_ppo_remote
        main_ppo_remote.RayPPOTrainer = RayCoTrainer
        
        super().run(config)

original_run_ppo = main_ppo.run_ppo

def custom_run_ppo(config, task_runner_class=None):
    custom_task_runner_class = ray.remote(num_cpus=1)(CustomTaskRunner)
    original_run_ppo(config, task_runner_class=custom_task_runner_class)

main_ppo.run_ppo = custom_run_ppo

if __name__ == "__main__":
    main_ppo.main()