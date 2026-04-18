from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
import joblib


def train_and_save(X_train, y_train, X_test, y_test, features):
    # Classification Model
    clf = DecisionTreeClassifier(max_depth=15, class_weight='balanced', random_state=42)
    clf.fit(X_train, y_train)
    clf_acc = accuracy_score(y_test, clf.predict(X_test))
    print(f"Classification Accuracy: {clf_acc:.2f}")
   
    # Save Models 
    joblib.dump(clf, '../models/clf_model.pkl')
    joblib.dump(features, '../models/features.pkl')
    
    print("All models saved successfully in /models folder.")
