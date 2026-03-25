## Plan: Multi-Label Email Classification Architecture

**TL;DR:** Complete the baseline single-label classification architecture, then extend it to support multi-label classification using Design Decision 1 (Chained Multi-Outputs). Design Decision 2 (Hierarchical Modelling) only needs design/documentation, NOT implementation.

---

## PHASE 1: Complete Baseline Architecture (Single-Label: Type 2 Only)

### Objective
Implement the foundational architecture that classifies only Type 2. This establishes the modular structure with SoC, encapsulation, and abstraction principles.

**Steps**
1. Implement `preprocess.py` functions - *Foundation for all data processing*
   - `get_input_data()`: Load both CSV files (AppGallery.csv, Purchasing.csv)
   - `de_duplication()`: Remove duplicate records
   - `noise_remover()`: Clean text data (remove special chars, normalize)
   - `translate_to_en()`: Handle multilingual data (use translation or keep English only)

2. Implement `embeddings.py` - *Transform text to numeric vectors*
   - `get_tfidf_embd()`: Generate TF-IDF embeddings from text columns (Ticket Summary + Interaction Content)

3. Implement `utils.py` - *Helper functions*
   - Functions to remove classes with few instances (threshold: < 5 instances)
   - Data filtering utilities

4. Complete `Data` class in `modelling/data_model.py` - *Encapsulation*
   - `__init__()`: Accept X (embeddings) and df (dataframe)
   - Split data into train/test (80/20)
   - Extract y2 column as target
   - Filter out rare classes
   - Store: X_train, X_test, y_train, y_test, train_df, test_df

5. Complete `modelling/modelling.py` - *Model orchestration*
   - `model_predict()`: Instantiate RandomForest, call train(), predict(), print_results()
   - `model_evaluate()`: Call model's evaluation methods

6. Verify `model/randomforest.py` completeness - *Concrete model implementation*
   - Ensure train(), predict(), print_results() work correctly

**Verification**
1. Run main.py successfully
2. Get classification report for Type 2 (y2 column)
3. Accuracy > random baseline (~33% if 3 classes)

**Relevant files**
- [preprocess.py](preprocess.py) - Implement all preprocessing functions
- [embeddings.py](embeddings.py) - TF-IDF embedding generation
- [utils.py](utils.py) - Helper for rare class removal
- [modelling/data_model.py](modelling/data_model.py) - Complete Data class __init__
- [modelling/modelling.py](modelling/modelling.py) - Model training/testing orchestration
- [Config.py](Config.py) - Already defines column names

**Decisions**
- Use train_test_split with 80/20 ratio and random_state=0
- Remove classes with < 5 instances to avoid data sparsity
- Combine Ticket Summary and Interaction Content for text features
- Use TF-IDF with max_features=5000, min_df=2

---

## PHASE 2: Design Decision 1 - Chained Multi-Outputs (IMPLEMENT)

### Objective
Extend architecture to classify three chained targets: (1) Type 2, (2) Type 2+Type 3, (3) Type 2+Type 3+Type 4

**Steps**
1. Modify `Data` class to support chained labels - *depends on Phase 1*
   - Create combined labels: 
     - y2_only = df['Type 2']
     - y2_y3 = df['Type 2'] + "_" + df['Type 3']
     - y2_y3_y4 = df['Type 2'] + "_" + df['Type 3'] + "_" + df['Type 4']
   - Handle missing values in Type 3 and Type 4 (use "Unknown" or filter out)
   - Split into 3 sets of targets: (y2_train, y2_test), (y2_y3_train, y2_y3_test), (y2_y3_y4_train, y2_y3_y4_test)
   - Same X_train/X_test for all three models

2. Create `ChainedClassifier` class in new file `model/chained.py` - *parallel with step 1*
   - Inherit from BaseModel
   - Constructor accepts Data object with three target sets
   - Instantiate 3 RandomForest models internally: rf_y2, rf_y2_y3, rf_y2_y3_y4
   - Implement train(): Train all 3 models sequentially
   - Implement predict(): Get predictions from all 3 models
   - Implement print_results(): Print classification reports for all 3 chain levels separately

3. Update `Config.py` - *quick modification*
   - Add configuration for chain combinations
   - Define separator for label concatenation (e.g., "_")

4. Modify `modelling/modelling.py` - *depends on step 2*
   - Update `model_predict()` to handle ChainedClassifier
   - Pass appropriate data object with chained targets

5. Update `main.py` logic - *depends on all previous steps*
   - After preprocessing, create chained data object
   - Instantiate ChainedClassifier instead of single RandomForest
   - Execute training and evaluation

**Verification**
1. Successfully train 3 models (Type 2, Type 2+3, Type 2+3+4)
2. Get separate accuracy for each chain level:
   - Level 1: Accuracy for Type 2 classification
   - Level 2: Accuracy for Type 2+Type 3 combination (expected ≤ Level 1)
   - Level 3: Accuracy for all three combined (expected ≤ Level 2)
3. Output shows cascading accuracy degradation as expected
4. Confusion matrices for each level

**Relevant files**
- [modelling/data_model.py](modelling/data_model.py) - Add chained label generation in Data class
- New file: `model/chained.py` - ChainedClassifier implementation
- [modelling/modelling.py](modelling/modelling.py) - Support chained modeling
- [main.py](main.py) - Orchestrate chained approach
- [Config.py](Config.py) - Add chain configuration

**Decisions**
- Use underscore "_" as separator for combined labels (e.g., "Suggestion_Payment_SubscriptionCancellation")
- Filter records where Type 3 or Type 4 are missing (NaN) for Levels 2 and 3
- Use same train/test split across all 3 models for fair comparison
- Report metrics: Accuracy, Precision, Recall, F1-score for each chain level
- Store predictions for error analysis

---

## PHASE 3: Design Decision 2 - Hierarchical Modelling (DESIGN ONLY, NO CODE)

### Objective
Design the hierarchical tree architecture where multiple model instances are created based on parent class predictions. This is for DOCUMENTATION only.

**Steps**
1. Create architecture sketch/diagram - *independent research task*
   - Draw tree structure showing model hierarchy
   - Level 1: One RandomForest for Type 2
   - Level 2: N models (one per Type 2 class) for Type 3
   - Level 3: N×M models (one per Type 2×Type 3 combination) for Type 4
   - Show data filtering flow between levels

2. Document components - *depends on step 1*
   - HierarchicalClassifier: Main orchestrator class
   - ModelNode: Represents each node in the tree (contains RandomForest + metadata)
   - DataFilter: Filters data based on parent predictions
   - TreeBuilder: Constructs model tree based on training data
   - PredictionRouter: Routes test data through appropriate model path

3. Document connectors - *depends on step 2*
   - Method calls: HierarchicalClassifier → ModelNode.train()
   - Data flow: DataFilter → ModelNode (filtered subsets)
   - Control flow: PredictionRouter determines which child node to activate
   - Callback: ModelNode reports results back to HierarchicalClassifier

4. Document data elements - *depends on step 2*
   - FilteredDataset: Contains X_train, y_train for specific class subset
   - ClassPath: Tuple representing (Type2_value, Type3_value) path in tree
   - ModelRegistry: Dictionary mapping ClassPath to ModelNode instances
   - HierarchicalPredictions: Nested structure storing predictions at each level

5. Analyze trade-offs - *parallel with documentation*
   - Benefits: Specialized models per path, interpretable decision flow
   - Drawbacks: Many models to manage, potential data sparsity in leaf nodes
   - Comparison with Design Decision 1

**Verification**
1. Sketch shows clear tree structure with 3 levels
2. All components identified and described
3. All connectors mapped with direction
4. Data elements defined with structure
5. Document includes example: "If Type 2 has 3 classes and Type 3 has 5 classes, total models = 1 + 3 + (3×5) = 19 models"

**Relevant files**
- New documentation file (e.g., Word doc or PDF): Contains sketches and architecture tables
- No code files - this is design-only

**Decisions**
- Minimum data threshold per node: 10 instances (if less, merge or skip)
- Tree depth: 3 levels (Type 2, Type 3, Type 4)
- Each node is independent RandomForest with same hyperparameters
- Prediction path follows greedy approach: best prediction at each level

---

## PHASE 4: Version Control & Documentation

### Objective
Set up Git repository and document all work for submission

**Steps**
1. Initialize Git repository - *can start anytime*
   - `git init` in project root
   - Create .gitignore (exclude __pycache__, .pyc, data/sensitive files if any)

2. Make initial commit with baseline - *depends on Phase 1*
   - Commit message: "Initial baseline: Single-label Type 2 classification"

3. Commit Design Decision 1 implementation - *depends on Phase 2*
   - Multiple commits showing incremental progress
   - Commit messages: "Add chained label generation", "Implement ChainedClassifier", "Integrate chained approach"

4. Document architecture in report - *parallel with implementation*
   - Create Word/PDF document with:
     - Sketch for Design Decision 1 (flowchart showing 3 models)
     - Sketch for Design Decision 2 (tree diagram)
     - Tables for Components, Connectors, Data Elements for both designs

5. Add instructor as collaborator - *before submission*
   - Push to GitHub/GitLab
   - Add instructor's username as collaborator

**Verification**
1. Minimum 5 meaningful commits showing progression
2. Clear commit messages describing changes
3. Repository accessible to instructor
4. Report contains all required sketches and tables

**Relevant files**
- `.gitignore` - Exclude unnecessary files
- Repository: GitHub/GitLab remote
- Report document: Word/PDF with architecture documentation

**Decisions**
- Use GitHub for version control
- Commit after each major milestone (not after every tiny change)
- Include README.md with project overview and run instructions
- Keep data files in repository (they're assignment-provided)

---

## CRITICAL CLARIFICATIONS

### Do We Need to Implement Design 2?
**NO.** The assignment explicitly states:
- Design Decision 1: Design (8 marks) + Implementation (16 marks) = 24 marks
- Design Decision 2: Design (10 marks) + Documentation only = 10 marks

Task 9 says: "develop a full working example for Design Choice 1" - only Design 1 needs code.

### What Does "Optimize Code" Mean?
The assignment background (Parts A, B, C) describes the EXISTING lab architecture that students already built. The phrase isn't asking to "optimize" but rather to **understand and extend** the modular architecture principles already in place:
- Separation of Concerns → Already done via separate files
- Encapsulation → Data class already exists
- Abstraction → BaseModel already exists

The task is to **extend** this architecture for multi-label classification, not optimize/refactor it.

---

## ✅ Confirmed Implementation Decisions

1. **Data Quality Check** - Handle empty/null values in Type 3 and Type 4
   - **CONFIRMED**: Option A - Filter out records with missing Type 3/Type 4 for chain levels 2 and 3
   - Rationale: Cleaner accuracy measurement, no artificial classes

2. **Class Imbalance** - Chained combinations may create class imbalance
   - **CONFIRMED**: Use class_weight='balanced' in RandomForest (already implemented)
   - No additional balancing techniques (SMOTE/undersampling) needed

3. **Evaluation Metrics** - Comprehensive performance analysis
   - **CONFIRMED**: Include Precision, Recall, F1-score, Confusion Matrix for EACH chain level
   - This enables detailed error analysis and per-class performance understanding

4. **Hyperparameter Tuning** - RandomForest parameters
   - **CONFIRMED**: No tuning - focus on architecture, not model optimization
   - Use existing n_estimators=1000, random_state=0
