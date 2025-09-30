import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import cv2
from PIL import Image
import matplotlib.pyplot as plt
from pathlib import Path
import shutil
from datetime import datetime
import json

# ============================================================================
# CONFIGURACIÓN GLOBAL
# ============================================================================

class Config:
    """Configuración central del proyecto"""
    
    # Rutas del proyecto
    BASE_DIR = Path("esp32_vision_project")
    DATASET_DIR = BASE_DIR / "01_dataset"
    TRAINING_DIR = BASE_DIR / "02_training"
    MODELS_DIR = BASE_DIR / "03_models"
    
    # Parámetros del modelo
    IMG_SIZE = 64  # Tamaño de imagen (64x64 píxeles)
    NUM_CLASSES = 4
    CLASSES = ['circle', 'square', 'triangle', 'rectangle']
    
    # Parámetros de entrenamiento
    BATCH_SIZE = 32
    EPOCHS = 30
    LEARNING_RATE = 0.001
    VALIDATION_SPLIT = 0.2
    
    # Parámetros de aumentación
    AUGMENTATION = True
    AUGMENTATION_FACTOR = 3  # Cuántas versiones aumentadas por imagen
    
    # Configuración ESP32
    ESP32_RAM_LIMIT = 100 * 1024  # 100KB para el modelo
    QUANTIZE = True  # Aplicar cuantización para reducir tamaño

# ============================================================================
# PARTE 1: GENERACIÓN Y PREPARACIÓN DE DATOS
# ============================================================================

class DataGenerator:
    """Genera datos sintéticos para entrenamiento inicial"""
    
    @staticmethod
    def create_shape_image(shape_type, size=64, variation=True):
        """Crea una imagen de una forma geométrica"""
        
        # Crear lienzo blanco
        img = np.ones((size, size, 1), dtype=np.uint8) * 255
        
        # Añadir variación aleatoria
        if variation:
            # Variación de posición
            offset_x = np.random.randint(-5, 5)
            offset_y = np.random.randint(-5, 5)
            # Variación de tamaño
            size_var = np.random.uniform(0.7, 1.2)
        else:
            offset_x = offset_y = 0
            size_var = 1.0
        
        center_x = size // 2 + offset_x
        center_y = size // 2 + offset_y
        
        if shape_type == 'circle':
            radius = int((size // 3) * size_var)
            cv2.circle(img, (center_x, center_y), radius, 0, -1)
            
        elif shape_type == 'square':
            side = int((size // 2) * size_var)
            x1 = center_x - side // 2
            y1 = center_y - side // 2
            x2 = center_x + side // 2
            y2 = center_y + side // 2
            cv2.rectangle(img, (x1, y1), (x2, y2), 0, -1)
            
        elif shape_type == 'triangle':
            side = int((size // 2) * size_var)
            pts = np.array([
                [center_x, center_y - side],
                [center_x - side, center_y + side//2],
                [center_x + side, center_y + side//2]
            ], np.int32)
            cv2.fillPoly(img, [pts], 0)
            
        elif shape_type == 'rectangle':
            width = int((size // 2) * size_var)
            height = int((size // 3) * size_var)
            x1 = center_x - width // 2
            y1 = center_y - height // 2
            x2 = center_x + width // 2
            y2 = center_y + height // 2
            cv2.rectangle(img, (x1, y1), (x2, y2), 0, -1)
        
        # Añadir ruido
        if variation:
            noise = np.random.normal(0, 5, img.shape).astype(np.uint8)
            img = cv2.add(img, noise)
        
        return img
    
    @staticmethod
    def generate_dataset(output_dir, samples_per_class=500):
        """Genera dataset completo de formas"""
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        for shape in Config.CLASSES:
            print(f"Generando {samples_per_class} imágenes de {shape}...")
            
            shape_dir = output_path / shape
            shape_dir.mkdir(exist_ok=True)
            
            for i in range(samples_per_class):
                img = DataGenerator.create_shape_image(shape, Config.IMG_SIZE)
                filename = shape_dir / f"{shape}_{i:04d}.png"
                cv2.imwrite(str(filename), img)
        
        print(f"Dataset generado en: {output_path}")

class DataAugmentation:
    """Aumentación de datos para mejorar el modelo"""
    
    @staticmethod
    def augment_image(image):
        """Aplica transformaciones aleatorias a una imagen"""
        
        augmented_images = []
        
        # Rotación
        for angle in [90, 180, 270]:
            if np.random.random() > 0.5:
                M = cv2.getRotationMatrix2D((Config.IMG_SIZE//2, Config.IMG_SIZE//2), angle, 1)
                rotated = cv2.warpAffine(image, M, (Config.IMG_SIZE, Config.IMG_SIZE))
                augmented_images.append(rotated)
        
        # Zoom
        if np.random.random() > 0.5:
            zoom_factor = np.random.uniform(0.8, 1.2)
            zoomed = cv2.resize(image, None, fx=zoom_factor, fy=zoom_factor)
            # Recortar o rellenar para mantener tamaño
            if zoomed.shape[0] > Config.IMG_SIZE:
                # Recortar
                start = (zoomed.shape[0] - Config.IMG_SIZE) // 2
                zoomed = zoomed[start:start+Config.IMG_SIZE, start:start+Config.IMG_SIZE]
            else:
                # Rellenar
                pad = (Config.IMG_SIZE - zoomed.shape[0]) // 2
                zoomed = cv2.copyMakeBorder(zoomed, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
            augmented_images.append(zoomed)
        
        # Ruido
        if np.random.random() > 0.5:
            noise = np.random.normal(0, 10, image.shape).astype(np.uint8)
            noisy = cv2.add(image, noise)
            augmented_images.append(noisy)
        
        # Desenfoque
        if np.random.random() > 0.5:
            blurred = cv2.GaussianBlur(image, (3, 3), 0)
            augmented_images.append(blurred)
        
        return augmented_images

# ============================================================================
# PARTE 2: CREACIÓN Y ENTRENAMIENTO DEL MODELO
# ============================================================================

class ModelBuilder:
    """Constructor de modelos de CNN"""
    
    @staticmethod
    def create_simple_model():
        """Modelo simple y eficiente para ESP32"""
        
        model = keras.Sequential([
            # Entrada
            layers.Input(shape=(Config.IMG_SIZE, Config.IMG_SIZE, 1)),
            
            # Bloque 1: Detección de bordes
            layers.Conv2D(8, (3, 3), activation='relu', padding='same'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Bloque 2: Características básicas
            layers.Conv2D(16, (3, 3), activation='relu', padding='same'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Bloque 3: Características complejas
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Clasificación
            layers.Flatten(),
            layers.Dense(64, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(Config.NUM_CLASSES, activation='softmax')
        ])
        
        return model
    
    @staticmethod
    def create_mobilenet_model():
        """Modelo basado en MobileNet (más avanzado)"""
        
        base_model = tf.keras.applications.MobileNetV2(
            input_shape=(Config.IMG_SIZE, Config.IMG_SIZE, 3),
            include_top=False,
            weights='imagenet',
            pooling='avg'
        )
        base_model.trainable = False
        
        model = keras.Sequential([
            layers.Input(shape=(Config.IMG_SIZE, Config.IMG_SIZE, 1)),
            layers.Conv2D(3, (1, 1)),  # Convertir de 1 a 3 canales
            base_model,
            layers.Dense(128, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(Config.NUM_CLASSES, activation='softmax')
        ])
        
        return model

class ModelTrainer:
    """Entrenador de modelos"""
    
    def __init__(self, model, model_name="shape_detector"):
        self.model = model
        self.model_name = model_name
        self.history = None
        
    def prepare_data(self, data_dir):
        """Prepara los datos para entrenamiento"""
        
        images = []
        labels = []
        
        data_path = Path(data_dir)
        
        for class_idx, class_name in enumerate(Config.CLASSES):
            class_dir = data_path / class_name
            if not class_dir.exists():
                print(f"Advertencia: No se encontró {class_dir}")
                continue
            
            class_images = list(class_dir.glob("*.png")) + list(class_dir.glob("*.jpg"))
            
            for img_path in class_images:
                # Cargar imagen
                img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue
                
                # Redimensionar si es necesario
                if img.shape != (Config.IMG_SIZE, Config.IMG_SIZE):
                    img = cv2.resize(img, (Config.IMG_SIZE, Config.IMG_SIZE))
                
                # Normalizar
                img = img.astype(np.float32) / 255.0
                
                images.append(img)
                labels.append(class_idx)
                
                # Aumentación de datos
                if Config.AUGMENTATION:
                    aug_images = DataAugmentation.augment_image(img)
                    for aug_img in aug_images[:Config.AUGMENTATION_FACTOR]:
                        images.append(aug_img.astype(np.float32) / 255.0)
                        labels.append(class_idx)
        
        # Convertir a arrays de numpy
        X = np.array(images)
        y = np.array(labels)
        
        # Añadir dimensión del canal
        X = np.expand_dims(X, -1)
        
        # Convertir etiquetas a one-hot
        y = keras.utils.to_categorical(y, Config.NUM_CLASSES)
        
        print(f"Dataset cargado: {X.shape[0]} imágenes")
        
        return X, y
    
    def train(self, train_dir, test_dir=None):
        """Entrena el modelo"""
        
        print("Preparando datos de entrenamiento...")
        X_train, y_train = self.prepare_data(train_dir)
        
        if test_dir:
            print("Preparando datos de prueba...")
            X_test, y_test = self.prepare_data(test_dir)
        else:
            # Dividir datos de entrenamiento
            split_idx = int(len(X_train) * (1 - Config.VALIDATION_SPLIT))
            X_test = X_train[split_idx:]
            y_test = y_train[split_idx:]
            X_train = X_train[:split_idx]
            y_train = y_train[:split_idx]
        
        # Compilar modelo
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=Config.LEARNING_RATE),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        # Callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_accuracy',
                patience=5,
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=3,
                min_lr=0.00001
            ),
            keras.callbacks.ModelCheckpoint(
                filepath=f'{Config.MODELS_DIR}/keras/{self.model_name}_best.h5',
                monitor='val_accuracy',
                save_best_only=True
            )
        ]
        
        # Entrenar
        print("\nIniciando entrenamiento...")
        print(f"Imágenes de entrenamiento: {len(X_train)}")
        print(f"Imágenes de validación: {len(X_test)}")
        
        self.history = self.model.fit(
            X_train, y_train,
            batch_size=Config.BATCH_SIZE,
            epochs=Config.EPOCHS,
            validation_data=(X_test, y_test),
            callbacks=callbacks,
            verbose=1
        )
        
        # Evaluación final
        test_loss, test_acc = self.model.evaluate(X_test, y_test, verbose=0)
        print(f"\n✓ Precisión final en prueba: {test_acc:.4f}")
        
        return test_acc
    
    def save_model(self):
        """Guarda el modelo en diferentes formatos"""
        
        # Crear directorios
        (Config.MODELS_DIR / "keras").mkdir(parents=True, exist_ok=True)
        (Config.MODELS_DIR / "tflite").mkdir(parents=True, exist_ok=True)
        (Config.MODELS_DIR / "cpp").mkdir(parents=True, exist_ok=True)
        
        # Guardar modelo Keras
        keras_path = Config.MODELS_DIR / "keras" / f"{self.model_name}.h5"
        self.model.save(keras_path)
        print(f"✓ Modelo Keras guardado: {keras_path}")
        
        # Convertir a TensorFlow Lite
        tflite_model = self.convert_to_tflite()
        
        # Guardar TFLite
        tflite_path = Config.MODELS_DIR / "tflite" / f"{self.model_name}.tflite"
        with open(tflite_path, 'wb') as f:
            f.write(tflite_model)
        print(f"✓ Modelo TFLite guardado: {tflite_path}")
        print(f"  Tamaño: {len(tflite_model) / 1024:.2f} KB")
        
        # Generar archivo C++ para ESP32
        cpp_path = Config.MODELS_DIR / "cpp" / f"{self.model_name}.h"
        self.generate_cpp_header(tflite_model, cpp_path)
        print(f"✓ Archivo C++ generado: {cpp_path}")
        
        return tflite_path, cpp_path
    
    def convert_to_tflite(self):
        """Convierte el modelo a TensorFlow Lite con optimizaciones"""
        
        converter = tf.lite.TFLiteConverter.from_keras_model(self.model)
        
        if Config.QUANTIZE:
            # Cuantización para reducir tamaño
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            converter.target_spec.supported_types = [tf.int8]
            converter.inference_input_type = tf.int8
            converter.inference_output_type = tf.int8
            
            # Datos representativos para cuantización
            def representative_dataset():
                for _ in range(100):
                    data = np.random.random((1, Config.IMG_SIZE, Config.IMG_SIZE, 1))
                    yield [data.astype(np.float32)]
            
            converter.representative_dataset = representative_dataset
        
        tflite_model = converter.convert()
        
        # Verificar tamaño
        model_size = len(tflite_model)
        if model_size > Config.ESP32_RAM_LIMIT:
            print(f"⚠️ Advertencia: Modelo ({model_size/1024:.2f}KB) excede límite ESP32 ({Config.ESP32_RAM_LIMIT/1024:.2f}KB)")
            print("   Considera reducir la complejidad del modelo")
        
        return tflite_model
    
    def generate_cpp_header(self, tflite_model, output_path):
        """Genera archivo header C++ para incluir en ESP32"""
        
        with open(output_path, 'w') as f:
            # Header
            f.write("/*\n")
            f.write(f" * Modelo TensorFlow Lite: {self.model_name}\n")
            f.write(f" * Generado: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f" * Tamaño: {len(tflite_model)} bytes\n")
            f.write(f" * Clases: {', '.join(Config.CLASSES)}\n")
            f.write(" */\n\n")
            
            f.write("#ifndef MODEL_DATA_H\n")
            f.write("#define MODEL_DATA_H\n\n")
            
            f.write("#include <Arduino.h>\n\n")
            
            # Configuración del modelo
            f.write(f"const int MODEL_INPUT_SIZE = {Config.IMG_SIZE};\n")
            f.write(f"const int MODEL_NUM_CLASSES = {Config.NUM_CLASSES};\n")
            f.write("const char* MODEL_CLASSES[] = {")
            f.write(', '.join([f'"{c}"' for c in Config.CLASSES]))
            f.write("};\n\n")
            
            # Datos del modelo
            f.write(f"const unsigned int model_data_len = {len(tflite_model)};\n")
            f.write("const unsigned char model_data[] PROGMEM = {\n")
            
            # Escribir bytes
            for i, byte in enumerate(tflite_model):
                if i % 12 == 0:
                    f.write("\n  ")
                f.write(f"0x{byte:02x}")
                if i < len(tflite_model) - 1:
                    f.write(", ")
            
            f.write("\n};\n\n")
            f.write("#endif // MODEL_DATA_H\n")
    
    def plot_training_history(self):
        """Grafica el historial de entrenamiento"""
        
        if not self.history:
            print("No hay historial de entrenamiento")
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        # Precisión
        axes[0].plot(self.history.history['accuracy'], label='Entrenamiento')
        axes[0].plot(self.history.history['val_accuracy'], label='Validación')
        axes[0].set_title('Precisión del Modelo')
        axes[0].set_xlabel('Época')
        axes[0].set_ylabel('Precisión')
        axes[0].legend()
        axes[0].grid(True)
        
        # Pérdida
        axes[1].plot(self.history.history['loss'], label='Entrenamiento')
        axes[1].plot(self.history.history['val_loss'], label='Validación')
        axes[1].set_title('Pérdida del Modelo')
        axes[1].set_xlabel('Época')
        axes[1].set_ylabel('Pérdida')
        axes[1].legend()
        axes[1].grid(True)
        
        plt.tight_layout()
        plt.savefig(Config.MODELS_DIR / 'training_history.png')
        plt.show()

# ============================================================================
# PARTE 3: EVALUACIÓN Y PRUEBAS
# ============================================================================

class ModelEvaluator:
    """Evaluador de modelos"""
    
    def __init__(self, model_path):
        """Carga un modelo para evaluación"""
        
        if model_path.endswith('.h5'):
            self.model = keras.models.load_model(model_path)
            self.is_tflite = False
        else:
            self.interpreter = tf.lite.Interpreter(model_path=model_path)
            self.interpreter.allocate_tensors()
            self.input_details = self.interpreter.get_input_details()
            self.output_details = self.interpreter.get_output_details()
            self.is_tflite = True
    
    def predict_image(self, image_path):
        """Predice la clase de una imagen"""
        
        # Cargar y preprocesar imagen
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (Config.IMG_SIZE, Config.IMG_SIZE))
        img = img.astype(np.float32) / 255.0
        img = np.expand_dims(img, axis=0)
        img = np.expand_dims(img, axis=-1)
        
        if self.is_tflite:
            # Predicción con TFLite
            input_data = img
            if self.input_details[0]['dtype'] == np.int8:
                input_scale = self.input_details[0]['quantization'][0]
                input_zero_point = self.input_details[0]['quantization'][1]
                input_data = (img / input_scale + input_zero_point).astype(np.int8)
            
            self.interpreter.set_tensor(self.input_details[0]['index'], input_data)
            self.interpreter.invoke()
            output_data = self.interpreter.get_tensor(self.output_details[0]['index'])
            
            if self.output_details[0]['dtype'] == np.int8:
                output_scale = self.output_details[0]['quantization'][0]
                output_zero_point = self.output_details[0]['quantization'][1]
                output_data = (output_data - output_zero_point) * output_scale
            
            predictions = output_data[0]
        else:
            # Predicción con Keras
            predictions = self.model.predict(img, verbose=0)[0]
        
        # Obtener clase predicha
        predicted_class = np.argmax(predictions)
        confidence = predictions[predicted_class]
        
        return Config.CLASSES[predicted_class], confidence, predictions
    
    def evaluate_dataset(self, test_dir):
        """Evalúa el modelo en un dataset completo"""
        
        results = {
            'total': 0,
            'correct': 0,
            'per_class': {c: {'total': 0, 'correct': 0} for c in Config.CLASSES}
        }
        
        test_path = Path(test_dir)
        
        for class_name in Config.CLASSES:
            class_dir = test_path / class_name
            if not class_dir.exists():
                continue
            
            for img_path in class_dir.glob("*.png"):
                predicted, confidence, _ = self.predict_image(str(img_path))
                
                results['total'] += 1
                results['per_class'][class_name]['total'] += 1
                
                if predicted == class_name:
                    results['correct'] += 1
                    results['per_class'][class_name]['correct'] += 1
        
        # Calcular métricas
        overall_accuracy = results['correct'] / results['total'] if results['total'] > 0 else 0
        
        print("\n" + "="*50)
        print("EVALUACIÓN DEL MODELO")
        print("="*50)
        print(f"Precisión Global: {overall_accuracy:.2%}")
        print(f"Total de imágenes: {results['total']}")
        print(f"Predicciones correctas: {results['correct']}")
        print("\nPrecisión por Clase:")
        print("-"*30)
        
        for class_name in Config.CLASSES:
            class_data = results['per_class'][class_name]
            if class_data['total'] > 0:
                class_accuracy = class_data['correct'] / class_data['total']
                print(f"{class_name:12s}: {class_accuracy:.2%} ({class_data['correct']}/{class_data['total']})")
        
        return results

# ============================================================================
# PARTE 4: HERRAMIENTAS DE CAPTURA CON ESP32
# ============================================================================

class ESP32CaptureTooler:
    """Herramienta para capturar imágenes desde ESP32"""
    
    @staticmethod
    def create_capture_script():
        """Genera script HTML/JS para capturar desde ESP32"""
        
        html_content = """
<!DOCTYPE html>
<html>
<head>
    <title>ESP32 Shape Capture Tool</title>
    <style>
        body { font-family: Arial; padding: 20px; }
        .container { max-width: 800px; margin: 0 auto; }
        #preview { border: 2px solid #ddd; margin: 20px 0; }
        button { padding: 10px 20px; margin: 5px; font-size: 16px; }
        .shape-btn { background: #4CAF50; color: white; }
        #status { margin: 20px 0; padding: 10px; background: #f0f0f0; }
    </style>
</head>
<body>
    <div class="container">
        <h1>🎯 Herramienta de Captura ESP32</h1>
        
        <div>
            <label>IP de tu ESP32: 
                <input type="text" id="esp32ip" placeholder="192.168.1.100" />
            </label>
            <button onclick="connectESP32()">Conectar</button>
        </div>
        
        <img id="preview" width="320" height="240" />
        
        <div>
            <h3>Capturar como:</h3>
            <button class="shape-btn" onclick="capture('circle')">⭕ Círculo</button>
            <button class="shape-btn" onclick="capture('square')">⬜ Cuadrado</button>
            <button class="shape-btn" onclick="capture('triangle')">🔺 Triángulo</button>
            <button class="shape-btn" onclick="capture('rectangle')">▬ Rectángulo</button>
        </div>
        
        <div id="status">
            <p>Capturas: <span id="count">0</span></p>
            <p id="message">Esperando conexión...</p>
        </div>
    </div>
    
    <script>
        let esp32url = '';
        let captureCount = 0;
        
        function connectESP32() {
            const ip = document.getElementById('esp32ip').value;
            esp32url = `http://${ip}`;
            document.getElementById('preview').src = `${esp32url}/capture`;
            document.getElementById('message').innerText = 'Conectado a ESP32';
            
            // Actualizar imagen cada 2 segundos
            setInterval(() => {
                document.getElementById('preview').src = `${esp32url}/capture?t=${Date.now()}`;
            }, 2000);
        }
        
        async function capture(shape) {
            try {
                const response = await fetch(`${esp32url}/save?shape=${shape}`);
                if (response.ok) {
                    captureCount++;
                    document.getElementById('count').innerText = captureCount;
                    document.getElementById('message').innerText = `${shape} capturado!`;
                }
            } catch (error) {
                alert('Error al capturar: ' + error);
            }
        }
    </script>
</body>
</html>
        """
        
        with open('capture_tool.html', 'w') as f:
            f.write(html_content)
        
        print("✓ Herramienta de captura creada: capture_tool.html")
        print("  1. Carga el código web server en tu ESP32")
        print("  2. Abre capture_tool.html en tu navegador")
        print("  3. Ingresa la IP de tu ESP32 y captura imágenes")

# ============================================================================
# SCRIPT PRINCIPAL DE ENTRENAMIENTO
# ============================================================================

def main():
    """Flujo completo de entrenamiento"""
    
    print("\n" + "="*60)
    print(" SISTEMA DE ENTRENAMIENTO ML PARA ESP32-CAM ")
    print("="*60)
    
    # Crear estructura de carpetas
    print("\n1. Creando estructura del proyecto...")
    for dir_path in [Config.DATASET_DIR, Config.TRAINING_DIR, Config.MODELS_DIR]:
        dir_path.mkdir(parents=True, exist_ok=True)
        for subdir in ['train', 'test', 'keras', 'tflite', 'cpp']:
            (dir_path / subdir).mkdir(exist_ok=True)
    
    # Generar datos sintéticos (opcional)
    print("\n2. ¿Generar datos sintéticos de prueba?")
    if input("   (s/n): ").lower() == 's':
        DataGenerator.generate_dataset(Config.DATASET_DIR / "train", samples_per_class=200)
        DataGenerator.generate_dataset(Config.DATASET_DIR / "test", samples_per_class=50)
    
    # Crear modelo
    print("\n3. Creando modelo de red neuronal...")
    model = ModelBuilder.create_simple_model()
    model.summary()
    
    # Entrenar
    print("\n4. Iniciando entrenamiento...")
    trainer = ModelTrainer(model, "shape_detector_v1")
    accuracy = trainer.train(
        str(Config.DATASET_DIR / "train"),
        str(Config.DATASET_DIR / "test")
    )
    
    # Guardar modelo
    print("\n5. Guardando modelos...")
    tflite_path, cpp_path = trainer.save_model()
    
    # Graficar resultados
    print("\n6. Generando gráficas...")
    trainer.plot_training_history()
    
    # Evaluar modelo
    print("\n7. Evaluando modelo TFLite...")
    evaluator = ModelEvaluator(str(tflite_path))
    results = evaluator.evaluate_dataset(str(Config.DATASET_DIR / "test"))
    
    # Generar herramienta de captura
    print("\n8. Generando herramienta de captura...")
    ESP32CaptureTooler.create_capture_script()
    
    # Resumen final
    print("\n" + "="*60)
    print(" ✓ ENTRENAMIENTO COMPLETADO ")
    print("="*60)
    print(f"Precisión alcanzada: {accuracy:.2%}")
    print(f"Modelo TFLite: {tflite_path}")
    print(f"Archivo para ESP32: {cpp_path}")
    print("\nPróximos pasos:")
    print("1. Copia el archivo .h al proyecto Arduino")
    print("2. Carga el código en tu ESP32-CAM")
    print("3. ¡Prueba la detección de formas!")
    
    # Guardar log
    with open(Config.MODELS_DIR / "training_log.json", "w") as f:
        json.dump({
            'timestamp': datetime.now().isoformat(),
            'accuracy': float(accuracy),
            'model_size_kb': os.path.getsize(tflite_path) / 1024,
            'classes': Config.CLASSES,
            'image_size': Config.IMG_SIZE,
            'epochs': Config.EPOCHS,
            'results': results
        }, f, indent=2)

if __name__ == "__main__":
    main()