from .TSRWKV import TSRWKV

def build_model(in_channels, num_classes, encoder_pretrained_path=None):
    model = TSRWKV(
        in_channels=in_channels, 
        num_classes=num_classes,
        encoder_pretrained_path=encoder_pretrained_path
    )
    return model
