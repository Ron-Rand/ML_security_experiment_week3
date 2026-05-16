import torch
import timm

def get_model(model_name):
    print(f"Loading model: {model_name}")
    model = timm.create_model(model_name, pretrained=True)
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    print(f"Model loaded on {device}")
    return model

# the two models we will use
MODELS = [
    "vit_base_patch16_224",
    "vit_small_patch16_224",
]

if __name__ == "__main__":
    for name in MODELS:
        m = get_model(name)
        print(f"{name}: {sum(p.numel() for p in m.parameters())/1e6:.1f}M parameters")
