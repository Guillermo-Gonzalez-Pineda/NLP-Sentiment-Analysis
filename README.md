# 🎵 Clasificación de Géneros Musicales - Rock vs Rap

Proyecto de clasificación de letras de canciones usando Deep Learning con PyTorch.

- Cuaderno 1   -
[![Open Cuaderno 1 In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/12E1ZfxLV-bFY0PizAfYbfT2rmt5tOl9L?usp=sharing)

- Cuaderno 2   -
[![Open Cuaderno 2 In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1iscmuqMkITEpWA-nDGuFrD0Gun-kEQXX?usp=sharing)

---

## 📖 Descripción

Implementación y comparación de 4 arquitecturas de Deep Learning para clasificar letras de canciones entre Rock y Rap:

1. **BengioNN** - Red neuronal densa con embeddings
2. **ElmanRNN** - Red neuronal recurrente
3. **Transformer** - Arquitectura basada en atención
4. **N-gramas** - Baseline con regresión logística

### Dataset
- **16,000 canciones** en español (8,000 Rock + 8,000 Rap)
- Preprocesamiento: tokenización, limpieza, eliminación de stopwords
- Vocabulario: ~15,000 tokens únicos

### Resultados
| Modelo | Precisión |
|--------|-----------|
| Transformer | ~91.09% |
| ElmanRNN | ~87.03% |
| BengioNN | ~89.16% |
| N-gramas | ~93.37% |

---

## 📂 Estructura

```
NLP-Sentiment-Analysis/
├── IA_TFA_Cuaderno1.ipynb          # Entrenamiento de modelos
├── Clasificación_Cuaderno_2.ipynb   # Evaluación y predicción
├── Informe_Trabajo_Final            # Informe del proyecto (en PDF)
└── README.md                        # Este archivo
```

---

## 🚀 Uso

### Opción 1: Google Colab (recomendado)

Haz clic en los badges de arriba para abrir los notebooks directamente en Colab con GPU gratuita.

### Opción 2: Local

1. **Instalar dependencias**
```bash
pip install -r requirements.txt
python -c "import nltk; nltk.download('stopwords')"
```

2. **Entrenamiento**  
Abre `IA_TFA_Cuaderno1.ipynb`:
- Carga y preprocesa el corpus
- Entrena los 4 modelos
- Guarda modelos entrenados (`.pt`, `.pkl`)

3. **Evaluación**  
Abre `Clasificación_Cuaderno_2.ipynb`:
- Carga modelos preentrenados
- Realiza predicciones en corpus de evaluación
- Genera CSV con resultados

---

## 🔧 Arquitecturas Implementadas (Ejemplo)

### BengioNN
- Embeddings: 64 dims
- Hidden layer: 32 neuronas
- Dropout: 0.3

### ElmanRNN
- Embeddings: 128 dims
- Hidden size: 64
- 2 capas recurrentes

### Transformer
- Embedding dim: 128
- 8 attention heads
- 2 decoder blocks
- Context size: 128 tokens

### N-gramas
- CountVectorizer (1-2 gramas)
- Logistic Regression

---

## 💡 Tecnologías

- **PyTorch** - Framework de Deep Learning
- **NLTK** - Procesamiento de lenguaje natural
- **scikit-learn** - Baseline y métricas
- **pandas** - Manipulación de datos

---

## 👨‍💻 Autor

**Guillermo González Pineda**  
📧 alu0101574899@ull.edu.es  
Inteligencia Artificial Avanzada - TFA  
Universidad de La Laguna - Ingeniería Informática  

---

## 📝 Notas

- Los notebooks están optimizados para Google Colab con GPU
- El entrenamiento puede tardar varios minutos por modelo en GPU
