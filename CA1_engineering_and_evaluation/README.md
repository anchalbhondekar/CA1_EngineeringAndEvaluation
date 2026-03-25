# Multi-Label Email Classification Architecture

**Course**: Engineering and Evaluating Artificial Intelligence (PGDAI_SEP24)  
**Institution**: National College of Ireland  
**Assignment**: Continuous Assessment 1 - Architectural Design for AI Systems  
**Date**: March 24, 2026

## 🎯 Project Overview

This project implements and evaluates two architectural approaches for multi-label email classification:
- **Design Decision 1: Chained Multi-Outputs** (Implemented)
- **Design Decision 2: Hierarchical Modelling** (Designed)

### Key Results
- **Level 1** (Type 2 only): **78.05% accuracy**
- **Level 2** (Type 2 + Type 3): **76.47% accuracy** (↓ 1.58%)
- **Level 3** (Type 2 + Type 3 + Type 4): **59.38% accuracy** (↓ 18.67%)

## 📊 Dataset

- **Source**: AppGallery.csv (122 records) + Purchasing.csv (84 records)
- **Total Records**: 206 (202 after deduplication)
- **Target Variables**:
  - Type 2: 3 classes (Problem/Fault, Suggestion, Others)
  - Type 3: 7 classes
  - Type 4: 14 classes

## 🏗️ Architecture Principles

### 1. Separation of Concerns (SoC)
- **Preprocessing** (`preprocess.py`): Data loading, cleaning, noise removal
- **Feature Engineering** (`embeddings.py`): TF-IDF vectorization
- **Modeling** (`model/`): Model implementations
- **Orchestration** (`main.py`, `main_chained.py`): Workflow control

### 2. Encapsulation
- **Data Class** (`ChainedData`): Wraps X, y, train/test splits
- **Model Class** (`ChainedClassifier`): Encapsulates three RandomForest instances

### 3. Abstraction
- **BaseModel**: Abstract class defining interface
- Uniform methods: `train()`, `predict()`, `print_results()`
- Easy extensibility for new models

## 📁 Project Structure

```
skeleton/
├── main.py                      # Phase 1: Baseline classifier
├── main_chained.py             # Phase 2: Chained multi-label classifier
├── Config.py                    # Configuration constants
├── preprocess.py               # Data preprocessing pipeline
├── embeddings.py               # TF-IDF embeddings generation
├── utils.py                    # Helper functions
├── model/
│   ├── base.py                # Abstract base model
│   ├── randomforest.py        # RandomForest implementation
│   └── chained.py             # ChainedClassifier
├── modelling/
│   ├── data_model.py          # Single-label data encapsulation
│   ├── chained_data_model.py # Multi-label data encapsulation
│   └── modelling.py           # Model orchestration
├── data/
│   ├── AppGallery.csv
│   └── Purchasing.csv
├── CA_Report.tex               # LaTeX report (full documentation)
└── README.md                   # This file
```

## 🚀 Installation & Setup

### Prerequisites
```bash
Python 3.8+
pip
```

### Install Dependencies
```bash
pip install pandas numpy scikit-learn
```

### Optional (for LaTeX compilation)
```bash
sudo apt-get install texlive-full  # Ubuntu/Debian
# or
brew install --cask mactex         # macOS
```

## ▶️ Running the Code

### Baseline Classifier (Phase 1)
```bash
python3 main.py
```

### Chained Multi-Label Classifier (Phase 2)
```bash
python3 main_chained.py
```

## 📈 Results Interpretation

### Design Decision 1: Chained Multi-Outputs

**Level 1: Type 2 Classification**
```
Accuracy: 78.05%
Classes: Others, Problem/Fault, Suggestion
Weighted F1-Score: 0.77
```

**Level 2: Type 2 + Type 3 Classification**
```
Accuracy: 76.47%
Unique Combinations: 14
Top: Suggestion_Payment (14 instances)
```

**Level 3: Type 2 + Type 3 + Type 4 Classification**
```
Accuracy: 59.38%
Unique Combinations: 21
Severe class imbalance observed
```

### Cascading Accuracy Degradation

The results demonstrate the assignment's key insight: **dependent variable accuracy is constrained by earlier predictions**.

```
Level 1: ███████████████████ 78.05%
Level 2: ██████████████████▓ 76.47% (↓ 1.58%)
Level 3: █████████████▓▓▓▓▓▓ 59.38% (↓ 18.67%)
```

## 🏛️ Design Decision 2: Hierarchical Modelling (Design Only)

### Architecture Overview
- **Tree Structure**: Level 1 (1 model) → Level 2 (3 models) → Level 3 (10-15 models)
- **Data Filtering**: Each model trains on subset filtered by parent prediction
- **Specialization**: Models specialize on specific class paths

### Advantages
✅ Per-path performance analysis  
✅ Specialized models for each branch  
✅ No combinatorial label explosion  
✅ Better interpretability  

### Disadvantages
❌ Complex implementation (15-20 model objects)  
❌ Higher memory requirements  
❌ Some paths may have insufficient training data  
❌ Difficult maintenance  

## 📄 Documentation

### LaTeX Report
Complete documentation is available in `CA_Report.tex` including:
- Architecture sketches (TikZ diagrams)
- Component/Connector/Data Element tables
- Detailed design comparison
- Code snippets and analysis

### Compile Report
```bash
pdflatex CA_Report.tex
pdflatex CA_Report.tex  # Run twice for references
```

## 🔄 Git Workflow

```bash
# View commit history
git log --oneline

# Expected commits:
# - Initial baseline
# - Phase 1: Baseline single-label classifier (78% accuracy)
# - Phase 2: Chained Multi-Label Classification complete
```

## 📊 Performance Metrics

| Metric | Level 1 | Level 2 | Level 3 |
|--------|---------|---------|---------|
| **Accuracy** | 78.05% | 76.47% | 59.38% |
| **Macro F1** | 0.73 | 0.63 | 0.35 |
| **Weighted F1** | 0.77 | 0.74 | 0.57 |
| **Classes** | 3 | 14 | 21 |
| **Train Samples** | 161 | 134 | 128 |
| **Test Samples** | 41 | 34 | 32 |

## 🧪 Testing & Validation

### Run Tests
```bash
# Test baseline
python3 main.py

# Test chained classifier
python3 main_chained.py

# Verify results match expectations
# Level 1: ~78% accuracy ✓
# Level 2: ~76% accuracy ✓
# Level 3: ~59% accuracy ✓
```

## 🔧 Configuration

Edit `Config.py` to modify:
```python
TICKET_SUMMARY = 'Ticket Summary'       # Input column
INTERACTION_CONTENT = 'Interaction content'
CLASS_COL = 'Type 2'                    # Primary target
TYPE_COLS = ['Type 2', 'Type 3', 'Type 4']
```

## 📚 Key Concepts Demonstrated

1. **Multi-Label vs Multi-Class Classification**
   - Multi-class: Single label per instance
   - Multi-label: Multiple dependent labels per instance

2. **Dependent Accuracy Cascade**
   - Type 3 accuracy ≤ Type 2 accuracy
   - Type 4 accuracy ≤ Type 3 accuracy

3. **Architectural Trade-offs**
   - Simplicity vs Interpretability
   - Memory vs Performance
   - Maintenance vs Specialization

## 🎓 Learning Outcomes

✅ Modular AI architecture design  
✅ Separation of Concerns implementation  
✅ Data encapsulation patterns  
✅ Model abstraction and inheritance  
✅ Multi-label classification strategies  
✅ Architectural decision analysis  

## 🐛 Troubleshooting

### Import Errors
```bash
# Ensure working directory is project root
cd "/path/to/skeleton"
python3 main_chained.py
```

### Missing Dependencies
```bash
pip install --user pandas numpy scikit-learn
```

### Data File Not Found
```bash
# Ensure data files exist
ls data/AppGallery.csv data/Purchasing.csv
```

## 📞 Contact & Submission

- **Repository**: [Add GitHub URL]
- **Instructor Access**: Add instructor as collaborator
- **Report**: `CA_Report.pdf` (compiled from LaTeX)

## 📝 Citation

```bibtex
@project{multilabel_email_2026,
  title={Multi-Label Email Classification: Architectural Design},
  author={Student Name},
  institution={National College of Ireland},
  year={2026},
  course={Engineering and Evaluating AI}
}
```

## 📜 License

Academic project for educational purposes.  
National College of Ireland - 2026

---

**Note**: This project demonstrates software engineering principles applied to AI systems. Focus is on architecture, modularity, and maintainability rather than pure ML performance optimization.
