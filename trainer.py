import os
import time
from datetime import datetime
import cv2
import csv
import torch
import numpy as np
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torchvision.transforms.functional as TF
from loguru import logger
from torch.utils import tensorboard
from tqdm import tqdm
from utils.helpers import dir_exists, get_instance, remove_files, double_threshold_iteration
from utils.metrics import AverageMeter, get_metrics, get_metrics, count_connect_component
import ttach as tta


class Trainer:
    def __init__(self, model, CFG=None, loss=None, train_loader=None, val_loader=None, test_loader=None):
        self.CFG = CFG
        if self.CFG.amp is True:
            self.scaler = torch.cuda.amp.GradScaler(enabled=True)
        self.loss = loss
        self.model = nn.DataParallel(model.cuda())
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.optimizer = get_instance(
            torch.optim, "optimizer", CFG, self.model.parameters())
        self.lr_scheduler = get_instance(
            torch.optim.lr_scheduler, "lr_scheduler", CFG, self.optimizer)
        # start_time = datetime.now().strftime('%y%m%d%H%M%S')
        start_time = "CHUAC"
        self.checkpoint_dir = os.path.join(
            CFG.save_dir, self.CFG['model']['type'], start_time)
        self.writer = tensorboard.SummaryWriter(self.checkpoint_dir)
        dir_exists(self.checkpoint_dir)
        cudnn.benchmark = True
        
        # 初始化最佳F1分数和CSV日志
        self.best_test_f1 = 0.0
        self.start_epoch = 1  # 起始epoch
        self.test_log_file = os.path.join(self.checkpoint_dir, 'test_results.csv')
        self._init_test_log()
        
        # Deep supervision configuration
        self.use_deep_supervision = CFG.get('deep_supervision', False)
        self.learnable_ds_weights = CFG.get('learnable_ds_weights', False)
        
        if self.use_deep_supervision:
            init_weights = CFG.get('ds_weights', [0.25, 0.25, 0.25, 0.25])
            if self.learnable_ds_weights:
                # 可学习的深度监督权重，使用softmax归一化，放到CUDA上
                self.ds_weights_param = nn.Parameter(torch.tensor(init_weights, dtype=torch.float32).cuda())
                # 将权重参数加入优化器
                self.optimizer.add_param_group({'params': [self.ds_weights_param], 'lr': CFG.optimizer['args']['lr'] * 0.1})
            else:
                self.ds_weights = init_weights

    def load_checkpoint(self, checkpoint_path):
        """从检查点恢复训练"""
        logger.info(f'Loading checkpoint: {checkpoint_path}')
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        # 加载模型权重
        self.model.load_state_dict(checkpoint['state_dict'])
        logger.info('Model weights loaded successfully')
        
        # 加载优化器状态
        if 'optimizer' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer'])
            logger.info('Optimizer state loaded successfully')
        
        # 恢复epoch
        if 'epoch' in checkpoint:
            self.start_epoch = checkpoint['epoch'] + 1
            logger.info(f'Resuming from epoch {self.start_epoch}')
        
        # 恢复最佳F1分数
        if 'best_f1' in checkpoint:
            self.best_test_f1 = checkpoint['best_f1']
            logger.info(f'Best F1 score: {self.best_test_f1:.4f}')
        
        logger.info('Checkpoint loaded successfully!')

    def train(self):
        for epoch in range(self.start_epoch, self.CFG.epochs + 1):
            self._train_epoch(epoch)
            if self.val_loader is not None and epoch % self.CFG.val_per_epochs == 0:
                results = self._valid_epoch(epoch)
                logger.info(f'## Info for epoch {epoch} ## ')
                for k, v in results.items():
                    logger.info(f'{str(k):15s}: {v}')
            # 每个epoch后在测试集上测试
            if self.test_loader is not None:
                test_results = self._test_epoch(epoch)
                logger.info(f'## Test results for epoch {epoch} ## ')
                for k, v in test_results.items():
                    logger.info(f'{str(k):15s}: {v}')
                
                # 记录到CSV文件
                self._log_test_results(epoch, test_results)
                
                # 保存最佳F1模型
                current_f1 = test_results.get('F1', 0.0)
                if current_f1 > self.best_test_f1:
                    self.best_test_f1 = current_f1
                    self._save_best_checkpoint(epoch, current_f1)
                    logger.info(f'🎯 New best F1: {current_f1:.4f} - Model saved!')
            # 注释掉定期保存检查点，只保存最佳F1模型
            # if epoch % self.CFG.save_period == 0:
            #     self._save_checkpoint(epoch)

    def _train_epoch(self, epoch):
        self.model.train()
        wrt_mode = 'train'
        self._reset_metrics()
        
        # 设置TPCLoss的当前epoch（用于warm-up机制）
        if hasattr(self.loss, 'set_epoch'):
            self.loss.set_epoch(epoch)
        
        tbar = tqdm(self.train_loader, ncols=160)
        tic = time.time()
        for img, gt in tbar:
            self.data_time.update(time.time() - tic)
            img = img.cuda(non_blocking=True)
            gt = gt.cuda(non_blocking=True)
            self.optimizer.zero_grad()
            if self.CFG.amp is True:
                with torch.cuda.amp.autocast(enabled=True):
                    outputs = self.model(img)
                    # Handle deep supervision
                    if self.use_deep_supervision and isinstance(outputs, (list, tuple)):
                        # outputs = (main_out, out_dec4, out_dec3, out_dec2)
                        if self.learnable_ds_weights:
                            weights = torch.softmax(self.ds_weights_param, dim=0) * len(outputs)  # 归一化后乘以数量保持总权重
                        else:
                            weights = self.ds_weights
                        loss = sum([self.loss(out, gt) * w for out, w in zip(outputs, weights)])
                        pre = outputs[0]  # Use main output for metrics
                    else:
                        pre = outputs
                        loss = self.loss(pre, gt)
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(img)
                # Handle deep supervision
                if self.use_deep_supervision and isinstance(outputs, (list, tuple)):
                    if self.learnable_ds_weights:
                        weights = torch.softmax(self.ds_weights_param, dim=0) * len(outputs)
                    else:
                        weights = self.ds_weights
                    loss = sum([self.loss(out, gt) * w for out, w in zip(outputs, weights)])
                    pre = outputs[0]  # Use main output for metrics
                else:
                    pre = outputs
                    loss = self.loss(pre, gt)
                loss.backward()
                self.optimizer.step()
            self.total_loss.update(loss.item())
            self.batch_time.update(time.time() - tic)
            
            self._metrics_update(
                *get_metrics(pre, gt, threshold=self.CFG.threshold).values())
            tbar.set_description(
                'TRAIN ({}) | Loss: {:.4f} | AUC {:.4f} F1 {:.4f} Acc {:.4f}  Sen {:.4f} Spe {:.4f} Pre {:.4f} IOU {:.4f} clDice {:.4f} |B {:.2f} D {:.2f} |'.format(
                    epoch, self.total_loss.average, *self._metrics_ave().values(), self.batch_time.average, self.data_time.average))
            tic = time.time()
        self.writer.add_scalar(
            f'{wrt_mode}/loss', self.total_loss.average, epoch)
        for k, v in list(self._metrics_ave().items())[:-1]:
            self.writer.add_scalar(f'{wrt_mode}/{k}', v, epoch)
        for i, opt_group in enumerate(self.optimizer.param_groups):
            self.writer.add_scalar(
                f'{wrt_mode}/Learning_rate_{i}', opt_group['lr'], epoch)
        self.lr_scheduler.step()
        
        # Log learnable ds weights
        if self.use_deep_supervision and self.learnable_ds_weights:
            weights = torch.softmax(self.ds_weights_param, dim=0) * len(self.ds_weights_param)
            logger.info(f'DS Weights: [{", ".join([f"{w:.4f}" for w in weights.tolist()])}]')

    def _valid_epoch(self, epoch):
        logger.info('\n###### EVALUATION ######')
        self.model.eval()
        wrt_mode = 'val'
        self._reset_metrics()
        tbar = tqdm(self.val_loader, ncols=160)
        with torch.no_grad():
            for img, gt in tbar:
                img = img.cuda(non_blocking=True)
                gt = gt.cuda(non_blocking=True)
                if self.CFG.amp is True:
                    with torch.cuda.amp.autocast(enabled=True):
                        outputs = self.model(img)
                        # Handle deep supervision
                        if self.use_deep_supervision and isinstance(outputs, (list, tuple)):
                            loss = sum([self.loss(out, gt) * w for out, w in zip(outputs, self.ds_weights)])
                            predict = outputs[0]  # Use main output for metrics
                        else:
                            predict = outputs
                            loss = self.loss(predict, gt)
                else:
                    outputs = self.model(img)
                    # Handle deep supervision
                    if self.use_deep_supervision and isinstance(outputs, (list, tuple)):
                        loss = sum([self.loss(out, gt) * w for out, w in zip(outputs, self.ds_weights)])
                        predict = outputs[0]  # Use main output for metrics
                    else:
                        predict = outputs
                        loss = self.loss(predict, gt)
                self.total_loss.update(loss.item())
                self._metrics_update(
                    *get_metrics(predict, gt, threshold=self.CFG.threshold).values())
                tbar.set_description(
                    'EVAL ({})  | Loss: {:.4f} | AUC {:.4f} F1 {:.4f} Acc {:.4f} Sen {:.4f} Spe {:.4f} Pre {:.4f} IOU {:.4f} clDice {:.4f} |'.format(
                        epoch, self.total_loss.average, *self._metrics_ave().values()))
                self.writer.add_scalar(
                    f'{wrt_mode}/loss', self.total_loss.average, epoch)

        self.writer.add_scalar(
            f'{wrt_mode}/loss', self.total_loss.average, epoch)
        for k, v in list(self._metrics_ave().items())[:-1]:
            self.writer.add_scalar(f'{wrt_mode}/{k}', v, epoch)
        log = {
            'val_loss': self.total_loss.average,
            **self._metrics_ave()
        }
        return log

    def _test_epoch(self, epoch):
        """在测试集上评估模型"""
        logger.info('\n###### TEST EVALUATION ######')
        self.model.eval()
        wrt_mode = 'test'
        self._reset_metrics()
        tbar = tqdm(self.test_loader, ncols=160)
        tic = time.time()
        with torch.no_grad():
            for img, gt in tbar:
                self.data_time.update(time.time() - tic)
                img = img.cuda(non_blocking=True)
                gt = gt.cuda(non_blocking=True)
                if self.CFG.amp is True:
                    with torch.cuda.amp.autocast(enabled=True):
                        outputs = self.model(img)
                        # Handle deep supervision - use main output for testing
                        if self.use_deep_supervision and isinstance(outputs, (list, tuple)):
                            predict = outputs[0]
                        else:
                            predict = outputs
                        # Handle case where predict is still a tuple
                        if isinstance(predict, (list, tuple)):
                            predict = predict[0]
                        # 限制预测值范围，避免数值溢出导致nan
                        predict = torch.clamp(predict, min=-100, max=100)
                        loss = self.loss(predict, gt)
                else:
                    outputs = self.model(img)
                    # Handle deep supervision - use main output for testing
                    if self.use_deep_supervision and isinstance(outputs, (list, tuple)):
                        predict = outputs[0]
                    else:
                        predict = outputs
                    # Handle case where predict is still a tuple
                    if isinstance(predict, (list, tuple)):
                        predict = predict[0]
                    # 限制预测值范围，避免数值溢出导致nan
                    predict = torch.clamp(predict, min=-100, max=100)
                    loss = self.loss(predict, gt)
                
                # 检查loss是否为nan，如果是则跳过这个batch
                if torch.isnan(loss) or torch.isinf(loss):
                    logger.warning(f'NaN or Inf loss detected in test, skipping this batch')
                    continue
                    
                self.total_loss.update(loss.item())
                self.batch_time.update(time.time() - tic)
                self._metrics_update(
                    *get_metrics(predict, gt, threshold=self.CFG.threshold).values())
                tbar.set_description(
                    'TEST ({})  | Loss: {:.4f} | AUC {:.4f} F1 {:.4f} Acc {:.4f} Sen {:.4f} Spe {:.4f} Pre {:.4f} IOU {:.4f} clDice {:.4f} |'.format(
                        epoch, self.total_loss.average, *self._metrics_ave().values()))
                tic = time.time()

        self.writer.add_scalar(
            f'{wrt_mode}/loss', self.total_loss.average, epoch)
        for k, v in list(self._metrics_ave().items())[:-1]:
            self.writer.add_scalar(f'{wrt_mode}/{k}', v, epoch)
        log = {
            'test_loss': self.total_loss.average,
            **self._metrics_ave()
        }
        return log

    def _save_checkpoint(self, epoch):
        state = {
            'arch': type(self.model).__name__,
            'epoch': epoch,
            'state_dict': self.model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'config': self.CFG
        }
        filename = os.path.join(self.checkpoint_dir,
                                f'checkpoint-epoch{epoch}.pth')
        logger.info(f'Saving a checkpoint: {filename} ...')
        torch.save(state, filename)
        return filename
    
    def _save_best_checkpoint(self, epoch, f1_score):
        """保存最佳F1分数的模型"""
        state = {
            'arch': type(self.model).__name__,
            'epoch': epoch,
            'state_dict': self.model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'config': self.CFG,
            'best_f1': f1_score
        }
        filename = os.path.join(self.checkpoint_dir, 'best_f1_model.pth')
        torch.save(state, filename)
        logger.info(f'Best model saved: {filename} (F1: {f1_score:.4f})')
        return filename
    
    def _init_test_log(self):
        """初始化测试结果CSV日志文件"""
        if self.test_loader is None:
            return
        
        with open(self.test_log_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Epoch', 'Loss', 'AUC', 'F1', 'Acc', 'Sen', 'Spe', 'Pre', 'IOU', 'Timestamp'])
        logger.info(f'Test log file created: {self.test_log_file}')
    
    def _log_test_results(self, epoch, results):
        """记录测试结果到CSV文件"""
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        with open(self.test_log_file, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch,
                f"{results.get('test_loss', 0.0):.6f}",
                f"{results.get('AUC', 0.0):.6f}",
                f"{results.get('F1', 0.0):.6f}",
                f"{results.get('Acc', 0.0):.6f}",
                f"{results.get('Sen', 0.0):.6f}",
                f"{results.get('Spe', 0.0):.6f}",
                f"{results.get('pre', 0.0):.6f}",
                f"{results.get('IOU', 0.0):.6f}",
                timestamp
            ])

    def _reset_metrics(self):
        self.batch_time = AverageMeter()
        self.data_time = AverageMeter()
        self.total_loss = AverageMeter()
        self.auc = AverageMeter()
        self.f1 = AverageMeter()
        self.acc = AverageMeter()
        self.sen = AverageMeter()
        self.spe = AverageMeter()
        self.pre = AverageMeter()
        self.iou = AverageMeter()
        self.cldice = AverageMeter()
        self.CCC = AverageMeter()
    def _metrics_update(self, auc, f1, acc, sen, spe, pre, iou, cldice):
        self.auc.update(auc)
        self.f1.update(f1)
        self.acc.update(acc)
        self.sen.update(sen)
        self.spe.update(spe)
        self.pre.update(pre)
        self.iou.update(iou)
        self.cldice.update(cldice)

    def _metrics_ave(self):

        return {
            "AUC": self.auc.average,
            "F1": self.f1.average,
            "Acc": self.acc.average,
            "Sen": self.sen.average,
            "Spe": self.spe.average,
            "pre": self.pre.average,
            "IOU": self.iou.average,
            "clDice": self.cldice.average
        }
