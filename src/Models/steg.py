import torch
from torch import nn
from Utils.model_utils import str_to_activation

class StegNetwork(nn.Module):
   def __init__(self, in_channels, out_channels, layers_per_stage=[4, 1], hidden_channels=50, kernel_sizes=[3,4,5], activation_fn=nn.ReLU(), batch_norm=False):
      super().__init__()
      self.in_channels = in_channels
      self.out_channels = out_channels
      self.layers_per_stage = layers_per_stage
      self.hidden_channels = hidden_channels
      self.kernel_sizes = kernel_sizes
      self.activation_fn = activation_fn
      self.batch_norm = batch_norm

      self._build_model()

   def _build_model(self):
      in_channels = self.in_channels
      self.stages = nn.ModuleList()
      for layers in self.layers_per_stage:
         branches = nn.ModuleList()
         for k in self.kernel_sizes:
            branch = self._branch(in_channels, self.hidden_channels, layers, k, self.activation_fn, self.batch_norm)
            branches.append(branch)

         in_channels = len(self.kernel_sizes) * self.hidden_channels
         self.stages.append(branches)

      self.final_conv = nn.Conv2d(in_channels, self.out_channels, kernel_size=1)
   
   def _branch(self, in_channels, out_channels, num_layers, kernel_size, activation_fn, batch_norm):
      layers = []
      for _ in range(num_layers):
         layers.append(nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding='same'))
         if batch_norm:
            layers.append(nn.BatchNorm2d(out_channels))
         layers.append(activation_fn)
         in_channels = out_channels

      return nn.Sequential(*layers)

   def forward(self, x):
      branch_outputs = []

      for stage in self.stages:
         branch_outputs = []
         for branch in stage:
            out = branch(x)
            branch_outputs.append(out)
         
         x = torch.cat(branch_outputs, dim=1)
        
      return self.final_conv(x)

   @classmethod
   def build_for_experiment(cls, in_channels, out_channels, network_name='network', trial=None):

      hidden_channels = trial.suggest_int(f'{network_name}_hidden_channels', 32, 192, step=16)

      # Kernel sizes - sample which ones to include
      kernel_sizes = []
      for k in [3, 4, 5, 7]:
         if trial.suggest_categorical(f'{network_name}_use_{k}x{k}', [True, False]):
            kernel_sizes.append(k)
      if not kernel_sizes:
         kernel_sizes = [3]

      # DETERMINE LAYER COUNT AND SIZE OF LAYERS
      MAX_STAGES = 4
      num_stages = trial.suggest_int(f'{network_name}_num_stages', 1, MAX_STAGES)
      layers_per_stage = []
      for stage_idx in range(num_stages):
         num_layers = trial.suggest_int(f'{network_name}_stage{stage_idx}_layers', 1, 6)
         layers_per_stage.append(num_layers)

      activation_fn = str_to_activation(trial.suggest_categorical(f'{network_name}_activation_fn', ['relu']))
      batch_norm = trial.suggest_categorical(f"{network_name}_batch_norm", [True, False])

      if out_channels == 'auto':
         out_channels = len(kernel_sizes) * hidden_channels

      return cls(
            in_channels,
            out_channels,
            layers_per_stage,
            hidden_channels,
            kernel_sizes,
            activation_fn,
            batch_norm
        )






