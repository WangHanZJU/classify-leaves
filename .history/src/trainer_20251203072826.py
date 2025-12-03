import time
import torch
import numpy as np
from tqdm.auto import tqdm
import os

class Trainer:
    def __init__(self, model, criterion, optimizer, scheduler, device, num_epochs, output_dir, model_filename='best_model.pth'):
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.num_epochs = num_epochs
        self.output_dir = output_dir
        self.model_filename = model_filename
        self.best_acc = 0.0
        
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)

    def train(self, train_loader, val_loader=None):
        epochs_no_improve = 0
        
        for epoch in range(self.num_epochs):
            start = time.time()
            self.model.train()
            running_loss = 0.0
            correct = 0
            total = 0
            
            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{self.num_epochs}")
            for inputs, labels in pbar:
                # Ensure tensors are contiguous to avoid "CUDA error: misaligned address"
                # especially when using Label Smoothing
                inputs = inputs.to(self.device).contiguous()
                labels = labels.to(self.device).contiguous()
                
                self.optimizer.zero_grad()
                outputs = self.model(inputs)
                
                # Loss is sum of 3 outputs
                # Ensure outputs are contiguous before loss calculation
                loss = sum(self.criterion(out.contiguous(), labels) for out in outputs)
                loss.backward()
                self.optimizer.step()
                
                running_loss += loss.item()
                # Use the first output for accuracy calculation during training (or average?)
                # 3.py used: _, predicted = torch.max(outputs[0], 1)
                if len(outputs) > 1:
                    # Simple average of logits for training accuracy monitoring
                    avg_output = torch.stack(outputs).mean(dim=0)
                    _, predicted = torch.max(avg_output, 1)
                else:
                    _, predicted = torch.max(outputs[0], 1)
                    
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
                pbar.set_postfix({'loss': loss.item()})

            epoch_loss = running_loss / len(train_loader)
            epoch_acc = correct / total

            if self.scheduler:
                self.scheduler.step()

            duration = time.time() - start
            print(f"Epoch {epoch+1}/{self.num_epochs}, Loss: {epoch_loss:.4f}, Accuracy: {epoch_acc:.4f}, Time: {duration:.2f}")

            # Validation logic if needed, or just save best based on train acc (as in 3.py logic seems to mix things or just use train acc for early stopping?)
            # 3.py used epoch_acc (which is train acc) for early stopping.
            
            current_acc = epoch_acc
            if val_loader:
                # Optional: Add validation loop here if val_loader is provided and different from train
                pass

            if current_acc <= self.best_acc + 0.002:
                epochs_no_improve += 1
            else:
                epochs_no_improve = 0
                self.best_acc = current_acc
                # Save best model
                save_path = os.path.join(self.output_dir, self.model_filename)
                self._save_checkpoint(save_path)
                print(f"Saved best model to {save_path}")

            if epochs_no_improve >= 3:
                print("Early stopping")
                break
        
        return self.best_acc

    def _save_checkpoint(self, path):
        if isinstance(self.model, torch.nn.DataParallel):
            torch.save(self.model.module.state_dict(), path)
        else:
            torch.save(self.model.state_dict(), path)

def predict_with_voting(model, dataloader, device, label_encoder_classes, weights=None):
    model.eval()
    predictions = []
    
    with torch.no_grad():
        for inputs in tqdm(dataloader, desc="Predicting"):
            inputs = inputs.to(device)
            outputs = model(inputs)
            
            if weights is None:
                # Default: Mean
                combined_output = torch.stack(outputs).mean(dim=0)
            else:
                # Weighted average
                if len(weights) != len(outputs):
                     raise ValueError(f"Length of weights ({len(weights)}) must match number of model outputs ({len(outputs)})")
                
                stacked = torch.stack(outputs) 
                w_tensor = torch.tensor(weights, device=device).view(-1, 1, 1)
                combined_output = (stacked * w_tensor).sum(dim=0)

            # Use argmax to get predicted classes
            preds = combined_output.argmax(dim=1)
            preds = label_encoder_classes[preds.cpu()]
            predictions.append(preds)
    
    predictions = [item for sublist in predictions for item in sublist]
    return predictions
