import argparse
import torch
from bunch import Bunch
from ruamel.yaml import YAML
from torch.utils.data import DataLoader
from model.TSRWKV import TSRWKV
from dataset import vessel_dataset
from tester import Tester
from utils import losses
from utils.helpers import get_instance


def main(data_path, weight_path, CFG, show, save_dir="save_picture"):
    checkpoint = torch.load(weight_path)
    CFG_ck = checkpoint['config']
    test_dataset = vessel_dataset(data_path, mode="test")
    test_loader = DataLoader(test_dataset, 1,
                             shuffle=False,  num_workers=16, pin_memory=True)
    
    
    model = TSRWKV(
        in_channels=1,
        num_classes=1,
        img_size=512,  
        encoder_pretrained_path=None 
    )
    
    loss = get_instance(losses, 'loss', CFG_ck)
    test = Tester(model, loss, CFG, checkpoint, test_loader, data_path, show=show, save_dir=save_dir)
    test.test()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("-dp", "--dataset_path", default="../dataset/CHUAC", type=str,
                        help="the path of dataset")
    parser.add_argument("-wp", "--weight_path", default="./saved_chuac/best_model.pth", type=str,
                        help='the path of weight.pt')
    parser.add_argument("--show", help="save predict image",
                        required=False, default=False, action="store_true")
    parser.add_argument("--save_dir", type=str, default=None,
                        help="Directory to save result images (img/gt/pre/pre_b). If not set, will save to 'save_picture' when --show is used.")
    args = parser.parse_args()
    yaml = YAML(typ='safe', pure=True)
    with open("config.yaml", encoding="utf-8") as file:
        CFG = Bunch(yaml.load(file))
    show = args.show or (args.save_dir is not None)
    save_dir = args.save_dir if args.save_dir is not None else "save_picture"
    main(args.dataset_path, args.weight_path, CFG, show, save_dir)
