import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# descargar dataset del banco con 45k registros
data = fetch_openml('bank-marketing', version=1, as_frame=True, parser='liac-arff')
df = data.frame.dropna()

print("Total de registros:", len(df))
print(df.head(), "\n")

# separar variables y pasar texto a 0 y 1
X = df.drop(columns=['Class'])
y = (df['Class'] == '2').astype(int)

num_cols = X.select_dtypes(include='number').columns.tolist()
X = pd.get_dummies(X, drop_first=True, dtype=int)

# 80 para entrenar y 20 para probar
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=10, stratify=y
)
X_train = X_train.copy()
X_test = X_test.copy()

# emparejar escalas de los numeros para que no afecte las distancias
scaler = StandardScaler()
X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
X_test[num_cols] = scaler.transform(X_test[num_cols])

# referencia minima respondiendo siempre la clase que mas se repite
dummy = DummyClassifier(strategy='most_frequent')
dummy.fit(X_train, y_train)
baseline_acc = accuracy_score(y_test, dummy.predict(X_test))
print(f"Baseline (DummyClassifier): {baseline_acc:.4f}\n")

# modelo knn probando con 5 vecinos
knn = KNeighborsClassifier(n_neighbors=5, metric='euclidean', n_jobs=-1)
knn.fit(X_train, y_train)
y_pred = knn.predict(X_test)

print(f"Accuracy KNN (k=5, euclidean): {accuracy_score(y_test, y_pred):.4f}")
print("Matriz de confusion:\n", confusion_matrix(y_test, y_pred))
print("\nReporte de clasificacion:")
print(classification_report(y_test, y_pred, target_names=['No suscribe', 'Suscribe']))

# probar varias combinaciones para ver cual da mejor porcentaje
comparacion = []
for k in [3, 7, 11, 15, 21]:
    for w in ['uniform', 'distance']:
        for m in ['euclidean', 'manhattan']:
            modelo = KNeighborsClassifier(n_neighbors=k, weights=w, metric=m, n_jobs=-1)
            modelo.fit(X_train, y_train)
            acc = accuracy_score(y_test, modelo.predict(X_test))
            comparacion.append({'k': k, 'weights': w, 'metric': m, 'accuracy': acc})

tabla = pd.DataFrame(comparacion).sort_values(by='accuracy', ascending=False)
print("Top configuraciones:")
print(tabla.head(8).to_string(index=False))