from model.TSRWKV import TSRWKV as _TSRWKV

class TSRWKV:
    def __new__(cls, **kwargs):
        return _TSRWKV(
            in_channels=kwargs.get('in_channels', 1),
            num_classes=kwargs.get('num_classes', 2),
            img_size=kwargs.get('img_size', 512),
            encoder_pretrained_path=kwargs.get('encoder_pretrained_path', None)
        )
