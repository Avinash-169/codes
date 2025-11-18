import ssl, certifi
ssl._create_default_https_context = lambda: ssl.create_default_context(cafile=certifi.where())
import torch
import torch.nn as nn
import torch.optim as optim
import Preprocess as pre
import models1 as models
import random
from torch.optim.lr_scheduler import ReduceLROnPlateau
import json
def train(model, train_loader, optimizer, criterion, device, epochs=10):
    model.train()
    for epoch in range(epochs):
        running_loss = 0.0
        correct = 0
        total = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)

            if isinstance(criterion, nn.BCELoss):
                labels = labels.float().unsqueeze(1)
                loss = criterion(outputs, labels)
                predicted = (outputs > 0.5).float()
            else:
                loss = criterion(outputs, labels)
                _, predicted = torch.max(outputs, 1)

            optimizer.zero_grad()
            loss.backward()
            # Gradient clipping for stable training
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss += loss.item()
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

        accuracy = 100 * correct / total
        print(f"Epoch [{epoch+1}/{epochs}] Loss: {running_loss/len(train_loader):.4f} Accuracy: {accuracy:.2f}%")

def evaluate(model, val_loader, criterion, device):
    model.eval()
    val_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)

            if isinstance(criterion, nn.BCELoss):
                labels = labels.float().unsqueeze(1)
                loss = criterion(outputs, labels)
                predicted = (outputs > 0.5).float()
            else:
                loss = criterion(outputs, labels)
                _, predicted = torch.max(outputs, 1)

            val_loss += loss.item()
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

    accuracy = 100 * correct / total
    avg_loss=val_loss / len(val_loader)
    print(f"Validation Loss: {avg_loss:.2f}, Validation Accuracy: {accuracy:.2f}%")
    return avg_loss, accuracy

def train_epoch_advanced(model, train_loader, criterion, optimizer, device):
    """Advanced training function that returns loss and accuracy"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    
    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100 * correct / total
    return epoch_loss, epoch_acc

def evaluate_random_minibatch(model, val_loader, criterion, device, num_batches=1):
    model.eval()
    val_loss = 0.0
    correct = 0
    total = 0
    # Pick random batch indices
    all_batches = list(val_loader)
    chosen_batches = random.sample(all_batches, min(num_batches, len(all_batches)))

    with torch.no_grad():
        for images, labels in chosen_batches:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)

            if isinstance(criterion, nn.BCELoss):
                labels = labels.float().unsqueeze(1)
                loss = criterion(outputs, labels)
                predicted = (outputs > 0.5).float()
            else:
                loss = criterion(outputs, labels)
                _, predicted = torch.max(outputs, 1)

            val_loss += loss.item()
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

    avg_accuracy = 100 * correct / total
    avg_loss = val_loss / len(chosen_batches)
    print(f"Random Mini-Batch Eval → Loss: {avg_loss:.4f}, Accuracy: {avg_accuracy:.2f}%")
    return avg_accuracy, avg_loss

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    path_to_data = "Blood cell Cancer [ALL]"
    train_loader, val_loader, classes = pre.load_data(data_dir=path_to_data, batch_size=32, augment=True)

    print(f"\nNumber of classes in dataset: {len(classes)}")
    print(f"Class names: {classes}")
    print(f"Size of training set: {len(train_loader.dataset)}")
    print(f"Size of validation set: {len(val_loader.dataset)}")

    print("\nDisplaying Sample Images from Dataset...")
    pre.visualize_data(train_loader, classes)

    task_type = "binary" if len(classes) == 2 else "multi"
    num_classes = len(classes) if task_type == "multi" else None
    
    # ===== ResNet Training for High Accuracy =====
    print("\n" + "="*60)
    print("Training ResNet50 for Maximum Accuracy")
    print("="*60)
    
    # Create ResNet model
    model = models.ResNetImageClassifier(
        num_classes=num_classes,
        model_type='resnet50',
        pretrained=True
    )
    model = model.to(device)
    
    # Try to get sample image for visualization
    try:
        sample_image, _ = next(iter(val_loader))
        sample_image = sample_image[0].unsqueeze(0).to(device)
        try:
            from models1 import visualize_layer_outputs as vis
            vis(model, sample_image)
        except Exception:
            pass
    except Exception as e:
        print(f"Warning: Could not get sample image: {e}")
    
    # Loss function
    criterion = nn.CrossEntropyLoss()
    
    # Two-stage training: First freeze backbone, then fine-tune
    print("\n=== Stage 1: Training classifier head only ===")
    
    # Freeze backbone layers initially
    for name, param in model.named_parameters():
        if 'fc' not in name:
            param.requires_grad = False
    
    # Use different learning rates for pretrained and new layers
    lr = 0.0001
    params_to_update = []
    for name, param in model.named_parameters():
        if param.requires_grad:
            if 'fc' in name:
                params_to_update.append({'params': param, 'lr': lr * 10})
            else:
                params_to_update.append({'params': param, 'lr': lr})
    
    optimizer = optim.AdamW(params_to_update, lr=lr, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.3, patience=3, min_lr=1e-7)
    
    # Training parameters
    epochs = 10
    best_val_acc = 0.0
    patience_counter = 0
    max_patience = 15
    stage1_epochs = 3 # Train classifier head for first 30 epochs
    
    print("\nStarting training...")
    for epoch in range(epochs):
        # Unfreeze all layers after stage 1
        if epoch == stage1_epochs:
            print("\n=== Stage 2: Fine-tuning all layers ===")
            for param in model.parameters():
                param.requires_grad = True
            
            # Recreate optimizer with lower learning rate for fine-tuning
            params_to_update = []
            for name, param in model.named_parameters():
                if 'fc' in name:
                    params_to_update.append({'params': param, 'lr': lr * 2})
                else:
                    params_to_update.append({'params': param, 'lr': lr * 0.1})
            
            optimizer = optim.AdamW(params_to_update, lr=lr, weight_decay=1e-4)
            scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.3, patience=5, min_lr=1e-7)
            patience_counter = 0
        
        # Train
        train_loss, train_acc = train_epoch_advanced(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        
        scheduler.step(val_loss)
        
        print(f"Epoch [{epoch+1}/{epochs}]")
        print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'model_state_dict': model.state_dict(),
                'num_classes': num_classes,
                'classes': classes,
                'model_type': 'resnet50',
                'val_acc': val_acc
            }, 'resnet_model.pth')
            print(f"  ✓ Saved best model with validation accuracy: {val_acc:.2f}%")
            patience_counter = 0
        else:
            patience_counter += 1
        
        # Early stopping
        if patience_counter >= max_patience:
            print(f"\nEarly stopping at epoch {epoch+1}")
            break
        
        print()
    
    print(f"\n{'='*60}")
    print(f"Training completed! Best validation accuracy: {best_val_acc:.2f}%")
    print(f"{'='*60}")
    
    # Save class mapping
    class_mapping = {i: class_name for i, class_name in enumerate(classes)}
    with open('class_mapping.json', 'w') as f:
        json.dump(class_mapping, f, indent=2)
    
    print(f"\nModel saved to: resnet_model.pth")
    print(f"Class mapping saved to: class_mapping.json")
    
    return

if __name__ == "__main__":
    main()