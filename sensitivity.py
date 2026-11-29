import torch
import numpy as np
from core.quantization import LSQQuantizer

class SensitivityController:
    def __init__(self, model, p_percentile=80, K_epochs=20):
        self.model = model
        self.p_percentile = p_percentile
        self.K_epochs = K_epochs
        self.quantizers = {}
        
        # Find all quantizers in the model and map them to their layer names
        for name, module in self.model.named_modules():
            if isinstance(module, LSQQuantizer) and not module.is_activation:
                self.quantizers[name] = module
        
    def compute_reconstruction_error(self, fp_activations, quant_activations):
        diff_norm = torch.norm(fp_activations - quant_activations, p=2)
        fp_norm = torch.norm(fp_activations, p=2)
        return (diff_norm / (fp_norm + 1e-8)).item()
        
    def adjust_bit_widths(self, layer_errors):
        if not layer_errors:
            return
            
        threshold = np.percentile(list(layer_errors.values()), self.p_percentile)
        
        for layer_name, error in layer_errors.items():
            quantizer = self.quantizers.get(layer_name)
            if quantizer:
                if error > threshold:
                    quantizer.set_bit_width(min(8, quantizer.bit_width + 1))
                else:
                    quantizer.set_bit_width(max(2, quantizer.bit_width - 1))