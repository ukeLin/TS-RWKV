import time
import os
import cv2
import torch
import numpy as np
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torchvision.transforms.functional as TF
from loguru import logger
from tqdm import tqdm
from trainer import Trainer
from utils.helpers import dir_exists, remove_files, double_threshold_iteration, double_threshold_iteration_fast
from utils.metrics import AverageMeter, get_metrics, get_metrics, count_connect_component
import ttach as tta


class Tester(Trainer):
    def __init__(self, model, loss, CFG, checkpoint, test_loader, dataset_path, show=True, save_dir="save_picture"):
        # super(Trainer, self).__init__()
        self.loss = loss
        self.CFG = CFG
        self.test_loader = test_loader
        self.model = nn.DataParallel(model.cuda())
        self.dataset_path = dataset_path
        self.show = show
        self.save_dir = save_dir
        self.model.load_state_dict(checkpoint['state_dict'])
        if self.show:
            dir_exists(self.save_dir)
            remove_files(self.save_dir)
        cudnn.benchmark = True

    def test(self):
        if self.CFG.tta:
            self.model = tta.SegmentationTTAWrapper(
                self.model, tta.aliases.d4_transform(), merge_mode='mean')
        self.model.eval()
        self._reset_metrics()
        tbar = tqdm(self.test_loader, ncols=150)
        tic = time.time()
        with torch.no_grad():
            for i, (img, gt) in enumerate(tbar):
                self.data_time.update(time.time() - tic)
                img = img.cuda(non_blocking=True)
                gt = gt.cuda(non_blocking=True)
                if self.CFG.amp is True:
                    with torch.cuda.amp.autocast(enabled=True):
                        outputs = self.model(img)
                        # Handle deep supervision - use main output for testing
                        if isinstance(outputs, (list, tuple)):
                            pre = outputs[0]
                        else:
                            pre = outputs
                        # 限制预测值范围，避免数值溢出导致nan
                        pre = torch.clamp(pre, min=-100, max=100)
                        loss = self.loss(pre, gt)
                else:
                    outputs = self.model(img)
                    # Handle deep supervision - use main output for testing
                    if isinstance(outputs, (list, tuple)):
                        pre = outputs[0]
                    else:
                        pre = outputs
                    # 限制预测值范围，避免数值溢出导致nan
                    pre = torch.clamp(pre, min=-100, max=100)
                    loss = self.loss(pre, gt)
                
                # 检查loss是否为nan，如果是则跳过这个batch
                if torch.isnan(loss) or torch.isinf(loss):
                    logger.warning(f'NaN or Inf loss detected in test, skipping this batch')
                    continue
                
                self.total_loss.update(loss.item())
                self.batch_time.update(time.time() - tic)

                if self.dataset_path.endswith("DRIVE"):
                    H, W = 584, 565
                elif self.dataset_path.endswith("CHASEDB1"):
                    H, W = 960, 999
                elif self.dataset_path.endswith("DCA1"):
                    H, W = 320, 320  # DCA1图像尺寸
                elif self.dataset_path.endswith("XCAD"):
                    H, W = 512, 512  # XCAD图像尺寸

                if not self.dataset_path.endswith("CHUAC") and not self.dataset_path.endswith("DCA1") and not self.dataset_path.endswith("XCAD"):
                    img = TF.crop(img, 0, 0, H, W)
                    gt = TF.crop(gt, 0, 0, H, W)
                    pre = TF.crop(pre, 0, 0, H, W)
                img = img[0,0,...]
                gt = gt[0,0,...]
                pre = pre[0,0,...]
                if self.show:
                    predict = torch.sigmoid(pre).cpu().detach().numpy()
                    predict_b = np.where(predict >= self.CFG.threshold, 1, 0)
                    cv2.imwrite(
                        os.path.join(self.save_dir, f"img{i}.png"), np.uint8(img.cpu().numpy()*255))
                    cv2.imwrite(
                        os.path.join(self.save_dir, f"gt{i}.png"), np.uint8(gt.cpu().numpy()*255))
                    cv2.imwrite(
                        os.path.join(self.save_dir, f"pre{i}.png"), np.uint8(predict*255))
                    cv2.imwrite(
                        os.path.join(self.save_dir, f"pre_b{i}.png"), np.uint8(predict_b*255))

                # 与训练时测试保持一致：直接使用threshold，不使用DTI
                self._metrics_update(
                    *get_metrics(pre, gt, threshold=self.CFG.threshold).values())
                tbar.set_description(
                    'TEST ({}) | Loss: {:.4f} | AUC {:.4f} F1 {:.4f} Acc {:.4f}  Sen {:.4f} Spe {:.4f} Pre {:.4f} IOU {:.4f} |B {:.2f} D {:.2f} |'.format(
                        i, self.total_loss.average, *self._metrics_ave().values(), self.batch_time.average, self.data_time.average))
                tic = time.time()
        logger.info(f"###### TEST EVALUATION ######")
        logger.info(f'test time:  {self.batch_time.average}')
        logger.info(f'     loss:  {self.total_loss.average}')
        if self.CFG.CCC:
            logger.info(f'     CCC:  {self.CCC.average}')
        for k, v in self._metrics_ave().items():
            logger.info(f'{str(k):5s}: {v}')
        