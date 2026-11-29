import torch
import torch.nn as nn
import torch.nn.utils.prune as prune

def apply_structured_pruning(model, amount=0.70):
    """
    Applies 70% L1-norm structured channel pruning to all Conv2d layers.
    Skips the first layer (Stem) and the final fully connected layer (Head).
    """
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            # Skip ONLY the stem (conv1) and head (fc) to preserve input/output fidelity
            if name == 'conv1' or name == 'fc':
                continue
                
            prune.ln_structured(
                module, 
                name='weight', 
                amount=amount, 
                n=1, 
                dim=0 # dim=0 prunes entire filters (channels)
            )
            prune.remove(module, 'weight') # Make pruning permanent
    
    print(f"Applied {amount*100}% structured pruning to intermediate layers.")
    return model