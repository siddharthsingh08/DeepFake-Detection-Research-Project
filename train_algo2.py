import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.xception import Xception, preprocess_input
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import BinaryCrossentropy
import cv2
import matplotlib.pyplot as plt

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

class DeepfakeDetector:
    def __init__(self, dataset_path):
        self.dataset_path = dataset_path
        self.img_size = (299, 299)
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    def extract_key_frames(self, video_path, max_frames=10):
        """
        Extract key frames from a video
        """
        frames = []
        cap = cv2.VideoCapture(video_path)
        frame_count = 0
        
        while cap.isOpened() and frame_count < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Every 5th frame as a key frame
            if frame_count % 5 == 0:
                frames.append(frame)
            
            frame_count += 1
        
        cap.release()
        return frames

    def detect_and_crop_faces(self, frames):
        """
        Detect and crop faces from frames
        """
        processed_frames = []
        for frame in frames:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
            
            if len(faces) > 0:
                # Take the first detected face
                (x, y, w, h) = faces[0]
                face = frame[y:y+h, x:x+w]
                
                # Resize face to model input size
                face_resized = cv2.resize(face, self.img_size)
                processed_frames.append(face_resized)
        
        return processed_frames

    def prepare_dataset(self, test_split=0.2, val_split=0.1):
        """
        Prepare dataset with train/test/validation splits
        """
        fake_path = os.path.join(self.dataset_path, 'fake')
        real_path = os.path.join(self.dataset_path, 'real')
        
        fake_videos = [os.path.join(fake_path, f) for f in os.listdir(fake_path) if f.endswith(('.mp4', '.avi'))]
        real_videos = [os.path.join(real_path, f) for f in os.listdir(real_path) if f.endswith(('.mp4', '.avi'))]
        
        # Combine and shuffle videos
        all_videos = fake_videos + real_videos
        labels = [0] * len(fake_videos) + [1] * len(real_videos)
        
        # Shuffle
        indices = np.random.permutation(len(all_videos))
        all_videos = [all_videos[i] for i in indices]
        labels = [labels[i] for i in indices]
        
        # Split indices
        total_videos = len(all_videos)
        test_idx = int(total_videos * (1 - test_split - val_split))
        val_idx = int(total_videos * (1 - val_split))
        
        train_videos, train_labels = all_videos[:test_idx], labels[:test_idx]
        test_videos, test_labels = all_videos[test_idx:val_idx], labels[test_idx:val_idx]
        val_videos, val_labels = all_videos[val_idx:], labels[val_idx:]
        
        return {
            'train': (train_videos, train_labels),
            'test': (test_videos, test_labels),
            'val': (val_videos, val_labels)
        }

    def data_generator(self, videos, labels, batch_size=32):
        """
        Custom data generator for video frames
        """
        while True:
            # Shuffle at each epoch
            indices = np.random.permutation(len(videos))
            videos = [videos[i] for i in indices]
            labels = [labels[i] for i in indices]
            
            for i in range(0, len(videos), batch_size):
                batch_videos = videos[i:i+batch_size]
                batch_labels = labels[i:i+batch_size]
                
                X_batch = []
                y_batch = []
                
                for video, label in zip(batch_videos, batch_labels):
                    # Extract key frames
                    frames = self.extract_key_frames(video)
                    
                    # Detect and crop faces
                    processed_frames = self.detect_and_crop_faces(frames)
                    
                    # Preprocess frames
                    processed_frames = [preprocess_input(np.expand_dims(frame, axis=0)) for frame in processed_frames]
                    
                    # Add to batch
                    X_batch.extend(processed_frames)
                    y_batch.extend([label] * len(processed_frames))
                
                yield np.vstack(X_batch), np.array(y_batch)

    def create_model(self):
        """
        Create Xception-based model as described in the paper
        """
        base_model = Xception(weights='imagenet', include_top=False, input_shape=(299, 299, 3))
        
        # Freeze base model layers
        for layer in base_model.layers:
            layer.trainable = False
        
        x = base_model.output
        x = GlobalAveragePooling2D()(x)
        x = Dropout(0.5)(x)
        x = Dense(1024, activation='relu')(x)
        x = Dropout(0.5)(x)
        output = Dense(1, activation='sigmoid')(x)
        
        model = Model(inputs=base_model.input, outputs=output)
        
        model.compile(
            optimizer=Adam(learning_rate=1e-4),
            loss=BinaryCrossentropy(),
            metrics=['accuracy']
        )
        
        return model

    def train(self, epochs=10, batch_size=32):
        """
        Train the deepfake detection model
        """
        # Prepare dataset
        dataset_splits = self.prepare_dataset()
        
        # Create model
        model = self.create_model()
        
        # Prepare generators
        train_generator = self.data_generator(
            dataset_splits['train'][0], 
            dataset_splits['train'][1], 
            batch_size
        )
        val_generator = self.data_generator(
            dataset_splits['val'][0], 
            dataset_splits['val'][1], 
            batch_size
        )
        
        # Train
        history = model.fit(
            train_generator,
            steps_per_epoch=len(dataset_splits['train'][0]) // batch_size,
            validation_data=val_generator,
            validation_steps=len(dataset_splits['val'][0]) // batch_size,
            epochs=epochs
        )
        
        # Evaluate on test set
        test_generator = self.data_generator(
            dataset_splits['test'][0], 
            dataset_splits['test'][1], 
            batch_size
        )
        test_loss, test_accuracy = model.evaluate(
            test_generator,
            steps=len(dataset_splits['test'][0]) // batch_size
        )
        
        print(f"Test Loss: {test_loss}, Test Accuracy: {test_accuracy}")
        
        return model, history

# Usage
def main():
    # Update this path to your Google Colab mounted drive path
    dataset_path = "/content/drive/MyDrive/FaceForensics++/"
    
    detector = DeepfakeDetector(dataset_path)
    model, history = detector.train()

if __name__ == '__main__':
    main()