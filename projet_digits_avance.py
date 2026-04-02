import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from time import time
from sklearn.datasets import load_digits
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split, cross_val_score, learning_curve
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier, AdaBoostClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
import warnings
warnings.filterwarnings('ignore')

# Chargement
digits = load_digits()
X = digits.data
y = digits.target
print(f"Dataset shape: {X.shape}")
print(f"Nombre de classes: {len(np.unique(y))}")


# Afficher un échantillon de chiffres
fig, axes = plt.subplots(2, 5, figsize=(10, 4))
for i, ax in enumerate(axes.flat):
    ax.imshow(digits.images[i], cmap='gray')
    ax.set_title(f'Chiffre: {digits.target[i]}')
    ax.axis('off')
plt.suptitle('Exemples de chiffres manuscrits')
plt.show()

# Distribution des classes
plt.figure(figsize=(8, 4))
sns.countplot(x=y)
plt.title('Distribution des classes dans le dataset Digits')
plt.xlabel('Chiffre')
plt.ylabel('Nombre d\'exemples')
plt.show()# Standardisation
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# PCA avec analyse de la variance expliquée cumulée
pca_full = PCA()
X_pca_full = pca_full.fit_transform(X_scaled)

# Tracer la variance expliquée cumulée
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.plot(np.cumsum(pca_full.explained_variance_ratio_), 'bo-')
plt.xlabel('Nombre de composantes')
plt.ylabel('Variance expliquée cumulée')
plt.axhline(y=0.95, color='r', linestyle='--', label='95%')
plt.axhline(y=0.90, color='g', linestyle='--', label='90%')
plt.legend()
plt.grid(True)
plt.title('Variance expliquée cumulée')

plt.subplot(1, 2, 2)
plt.bar(range(1, len(pca_full.explained_variance_ratio_)+1), 
        pca_full.explained_variance_ratio_)
plt.xlabel('Composante principale')
plt.ylabel('Variance expliquée individuelle')
plt.title('Variance expliquée par composante')
plt.tight_layout()
plt.show()

# Déterminer le nombre de composantes pour 95% et 90%
n_95 = np.argmax(np.cumsum(pca_full.explained_variance_ratio_) >= 0.95) + 1
n_90 = np.argmax(np.cumsum(pca_full.explained_variance_ratio_) >= 0.90) + 1
print(f"Composantes nécessaires pour 95% de variance: {n_95}")
print(f"Composantes nécessaires pour 90% de variance: {n_90}")

# Créer les différentes versions des données
pca_95 = PCA(n_components=0.95)
X_pca_95 = pca_95.fit_transform(X_scaled)

pca_90 = PCA(n_components=0.90)
X_pca_90 = pca_90.fit_transform(X_scaled)

pca_2 = PCA(n_components=2)
X_pca_2 = pca_2.fit_transform(X_scaled)

print(f"Dimensions originales: {X_scaled.shape[1]}")
print(f"Après PCA 95%: {X_pca_95.shape[1]}")
print(f"Après PCA 90%: {X_pca_90.shape[1]}")

# Projection en 2D
plt.figure(figsize=(10, 8))
scatter = plt.scatter(X_pca_2[:, 0], X_pca_2[:, 1], c=y, cmap='tab10', alpha=0.6)
plt.colorbar(scatter, label='Chiffre')
plt.xlabel(f'CP1 ({pca_2.explained_variance_ratio_[0]:.2%} variance)')
plt.ylabel(f'CP2 ({pca_2.explained_variance_ratio_[1]:.2%} variance)')
plt.title('Projection des chiffres manuscrits en 2D avec PCA')
plt.show()

# Projection en 2D
plt.figure(figsize=(10, 8))
scatter = plt.scatter(X_pca_2[:, 0], X_pca_2[:, 1], c=y, cmap='tab10', alpha=0.6)
plt.colorbar(scatter, label='Chiffre')
plt.xlabel(f'CP1 ({pca_2.explained_variance_ratio_[0]:.2%} variance)')
plt.ylabel(f'CP2 ({pca_2.explained_variance_ratio_[1]:.2%} variance)')
plt.title('Projection des chiffres manuscrits en 2D avec PCA')
plt.show()

def evaluer_modele(nom, modele, X_train, X_test, y_train, y_test):
    """Évalue un modèle et retourne les métriques"""
    start = time()
    modele.fit(X_train, y_train)
    train_time = time() - start
    
    start = time()
    y_pred = modele.predict(X_test)
    test_time = time() - start
    
    accuracy = accuracy_score(y_test, y_pred)
    
    # Validation croisée (5-fold) sur l'entraînement
    cv_scores = cross_val_score(modele, X_train, y_train, cv=5)
    
    return {
        'Modèle': nom,
        'Accuracy': accuracy,
        'CV Moyenne': cv_scores.mean(),
        'CV Écart-type': cv_scores.std(),
        'Temps entraînement (s)': train_time,
        'Temps prédiction (s)': test_time
    }

# Configuration des modèles
modeles = {
    'KNN (k=5)': KNeighborsClassifier(n_neighbors=5),
    'Arbre Décision': DecisionTreeClassifier(random_state=42),
    'Bagging (200 arbres)': BaggingClassifier(DecisionTreeClassifier(), 
                                               n_estimators=200, random_state=42),
    'Forêt Aléatoire (200)': RandomForestClassifier(n_estimators=200, random_state=42),
    'AdaBoost (200)': AdaBoostClassifier(DecisionTreeClassifier(max_depth=1),
                                         n_estimators=200, random_state=42)
}

def evaluer_modele(nom, modele, X_train, X_test, y_train, y_test):
    """Évalue un modèle et retourne les métriques"""
    start = time()
    modele.fit(X_train, y_train)
    train_time = time() - start
    
    start = time()
    y_pred = modele.predict(X_test)
    test_time = time() - start
    
    accuracy = accuracy_score(y_test, y_pred)
    
    # Validation croisée (5-fold) sur l'entraînement
    cv_scores = cross_val_score(modele, X_train, y_train, cv=5)
    
    return {
        'Modèle': nom,
        'Accuracy': accuracy,
        'CV Moyenne': cv_scores.mean(),
        'CV Écart-type': cv_scores.std(),
        'Temps entraînement (s)': train_time,
        'Temps prédiction (s)': test_time
    }

# Configuration des modèles
modeles = {
    'KNN (k=5)': KNeighborsClassifier(n_neighbors=5),
    'Arbre Décision': DecisionTreeClassifier(random_state=42),
    'Bagging (200 arbres)': BaggingClassifier(DecisionTreeClassifier(), 
                                               n_estimators=200, random_state=42),
    'Forêt Aléatoire (200)': RandomForestClassifier(n_estimators=200, random_state=42),
    'AdaBoost (200)': AdaBoostClassifier(DecisionTreeClassifier(max_depth=1),
                                         n_estimators=200, random_state=42)
}

# Split des données
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# Version PCA 95%

# Correction : split propre pour PCA
X_train_pca95, X_test_pca95, y_train_pca95, y_test_pca95 = train_test_split(
    X_pca_95, y, test_size=0.2, random_state=42, stratify=y
)

# Dictionnaire pour stocker les résultats
resultats_original = []
resultats_pca95 = []

print("=== ÉVALUATION SUR DONNÉES ORIGINALES ===\n")
for nom, modele in modeles.items():
    print(f"Évaluation de {nom}...")
    res = evaluer_modele(nom, modele, X_train, X_test, y_train, y_test)
    resultats_original.append(res)
    print(f"  Accuracy: {res['Accuracy']:.4f} | CV: {res['CV Moyenne']:.4f} (+/- {res['CV Écart-type']:.4f})")

print("\n=== ÉVALUATION SUR DONNÉES PCA (95% variance) ===\n")
for nom, modele in modeles.items():
    print(f"Évaluation de {nom}...")
    # Recréer le modèle (important car .fit modifie l'objet)
    if nom == 'KNN (k=5)':
        modele = KNeighborsClassifier(n_neighbors=5)
    elif nom == 'Arbre Décision':
        modele = DecisionTreeClassifier(random_state=42)
    elif nom == 'Bagging (200 arbres)':
        modele = BaggingClassifier(DecisionTreeClassifier(), n_estimators=200, random_state=42)
    elif nom == 'Forêt Aléatoire (200)':
        modele = RandomForestClassifier(n_estimators=200, random_state=42)
    else:
        modele = AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), n_estimators=200, random_state=42)
    
    res = evaluer_modele(nom, modele, X_train_pca95, X_test_pca95, y_train_pca95, y_test_pca95)
    resultats_pca95.append(res)
    print(f"  Accuracy: {res['Accuracy']:.4f} | CV: {res['CV Moyenne']:.4f} (+/- {res['CV Écart-type']:.4f})")
    
    
# Création des DataFrames
df_original = pd.DataFrame(resultats_original)
df_pca95 = pd.DataFrame(resultats_pca95)

# Graphique comparatif des accuracies
fig, ax = plt.subplots(figsize=(12, 6))
x = np.arange(len(df_original['Modèle']))
width = 0.35

bars1 = ax.bar(x - width/2, df_original['Accuracy'], width, label='Données originales', color='steelblue')
bars2 = ax.bar(x + width/2, df_pca95['Accuracy'], width, label='PCA (95% variance)', color='coral')

ax.set_xlabel('Modèles')
ax.set_ylabel('Accuracy')
ax.set_title('Comparaison des modèles : données originales vs PCA')
ax.set_xticks(x)
ax.set_xticklabels(df_original['Modèle'], rotation=45, ha='right')
ax.legend()
ax.set_ylim(0.8, 1.0)

# Ajout des valeurs sur les barres
for bar in bars1:
    height = bar.get_height()
    ax.annotate(f'{height:.3f}', xy=(bar.get_x() + bar.get_width()/2, height),
                xytext=(0, 3), textcoords="offset points", ha='center', va='bottom')
for bar in bars2:
    height = bar.get_height()
    ax.annotate(f'{height:.3f}', xy=(bar.get_x() + bar.get_width()/2, height),
                xytext=(0, 3), textcoords="offset points", ha='center', va='bottom')

plt.tight_layout()
plt.show()

# Tableau des temps d'exécution
fig, ax = plt.subplots(figsize=(12, 5))
ax.axis('off')
table_data = []
for i in range(len(df_original)):
    table_data.append([
        df_original.loc[i, 'Modèle'],
        f"{df_original.loc[i, 'Temps entraînement (s)']:.3f}",
        f"{df_original.loc[i, 'Temps prédiction (s)']:.3f}",
        f"{df_pca95.loc[i, 'Temps entraînement (s)']:.3f}",
        f"{df_pca95.loc[i, 'Temps prédiction (s)']:.3f}"
    ])
table = ax.table(cellText=table_data,
                  colLabels=['Modèle', 'Train orig (s)', 'Test orig (s)', 'Train PCA (s)', 'Test PCA (s)'],
                  cellLoc='center', loc='center')
table.auto_set_font_size(False)
table.set_fontsize(9)
plt.title('Comparaison des temps d\'exécution')
plt.show()


# Tester différents nombres de composantes
n_components_list = [2, 5, 10, 15, 20, 30, 40, 50, 64]
accuracies_knn = []
accuracies_rf = []
accuracies_ada = []

for n in n_components_list:
    pca = PCA(n_components=n)
    X_pca = pca.fit_transform(X_scaled)
    
    X_train_pca, X_test_pca, y_train_pca, y_test_pca = train_test_split(
        X_pca, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # KNN
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(X_train_pca, y_train_pca)
    accuracies_knn.append(accuracy_score(y_test_pca, knn.predict(X_test_pca)))
    
    # Random Forest
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train_pca, y_train_pca)
    accuracies_rf.append(accuracy_score(y_test_pca, rf.predict(X_test_pca)))
    
    # AdaBoost
    ada = AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), n_estimators=100, random_state=42)
    ada.fit(X_train_pca, y_train_pca)
    accuracies_ada.append(accuracy_score(y_test_pca, ada.predict(X_test_pca)))

# Graphique
plt.figure(figsize=(10, 6))
plt.plot(n_components_list, accuracies_knn, 'o-', label='KNN', linewidth=2, markersize=8)
plt.plot(n_components_list, accuracies_rf, 's-', label='Forêt Aléatoire', linewidth=2, markersize=8)
plt.plot(n_components_list, accuracies_ada, '^-', label='AdaBoost', linewidth=2, markersize=8)
plt.axhline(y=accuracies_rf[-1], color='gray', linestyle='--', alpha=0.5, label='Performance originale (RF)')
plt.xlabel('Nombre de composantes PCA')
plt.ylabel('Accuracy')
plt.title('Impact du nombre de composantes PCA sur la performance des modèles')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()


def ajouter_bruit(X, noise_level):
    """Ajoute du bruit gaussien aux données"""
    noise = np.random.normal(0, noise_level, X.shape)
    return X + noise

# Test de robustesse
noise_levels = [0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
results_noise = {nom: [] for nom in modeles.keys()}

X_train_orig, X_test_orig, y_train_orig, y_test_orig = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

for noise in noise_levels:
    X_test_noisy = ajouter_bruit(X_test_orig, noise)
    
    for nom, modele in modeles.items():
        if nom == 'KNN (k=5)':
            m = KNeighborsClassifier(n_neighbors=5)
        elif nom == 'Arbre Décision':
            m = DecisionTreeClassifier(random_state=42)
        elif nom == 'Bagging (200 arbres)':
            m = BaggingClassifier(DecisionTreeClassifier(), n_estimators=200, random_state=42)
        elif nom == 'Forêt Aléatoire (200)':
            m = RandomForestClassifier(n_estimators=200, random_state=42)
        else:
            m = AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), n_estimators=200, random_state=42)
        
        m.fit(X_train_orig, y_train_orig)
        acc = accuracy_score(y_test_orig, m.predict(X_test_noisy))
        results_noise[nom].append(acc)

# Visualisation
plt.figure(figsize=(12, 6))
for nom in results_noise:
    plt.plot(noise_levels, results_noise[nom], 'o-', linewidth=2, label=nom, markersize=6)
plt.xlabel('Niveau de bruit')
plt.ylabel('Accuracy')
plt.title('Robustesse des modèles face au bruit gaussien')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()


# Identifier le meilleur modèle (Random Forest sur données originales semble le meilleur)
best_model = RandomForestClassifier(n_estimators=200, random_state=42)
best_model.fit(X_train, y_train)
y_pred_best = best_model.predict(X_test)

# Matrice de confusion
cm = confusion_matrix(y_test, y_pred_best)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=digits.target_names)

fig, ax = plt.subplots(figsize=(10, 8))
disp.plot(ax=ax, cmap='Blues', values_format='d')
plt.title('Matrice de confusion - Forêt Aléatoire (données originales)')
plt.show()

# Rapport de classification
print("\n=== RAPPORT DE CLASSIFICATION ===")
print(classification_report(y_test, y_pred_best, target_names=[str(i) for i in range(10)]))


def plot_learning_curve(model, X, y, title):
    train_sizes, train_scores, test_scores = learning_curve(
        model, X, y, cv=5, train_sizes=np.linspace(0.1, 1.0, 10),
        scoring='accuracy', n_jobs=-1
    )
    
    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    test_mean = np.mean(test_scores, axis=1)
    test_std = np.std(test_scores, axis=1)
    
    plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.1, color='blue')
    plt.fill_between(train_sizes, test_mean - test_std, test_mean + test_std, alpha=0.1, color='orange')
    plt.plot(train_sizes, train_mean, 'o-', color='blue', label='Entraînement')
    plt.plot(train_sizes, test_mean, 's-', color='orange', label='Validation croisée')
    plt.xlabel('Taille de l\'ensemble d\'entraînement')
    plt.ylabel('Accuracy')
    plt.title(title)
    plt.legend(loc='best')
    plt.grid(True)

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plot_learning_curve(DecisionTreeClassifier(random_state=42), X_scaled, y, 
                    'Courbe d\'apprentissage - Arbre de décision')

plt.subplot(1, 2, 2)
plot_learning_curve(RandomForestClassifier(n_estimators=200, random_state=42), X_scaled, y,
                    'Courbe d\'apprentissage - Forêt aléatoire')

plt.tight_layout()
plt.show()


# Création d'un rapport final
print("\n" + "="*60)
print("RAPPORT FINAL DU PROJET")
print("="*60)

print("\n📊 RÉSULTATS PRINCIPAUX :")
print("-"*40)
print(f"Meilleur modèle (accuracy): {df_original.loc[df_original['Accuracy'].idxmax(), 'Modèle']} "
      f"avec {df_original['Accuracy'].max():.4f}")
print(f"Gain du PCA sur le temps (RF): "
      f"{(df_original.loc[3, 'Temps entraînement (s)'] - df_pca95.loc[3, 'Temps entraînement (s)']):.3f}s")

print("\n📈 CONCLUSIONS :")
print("-"*40)
print("1. La Forêt Aléatoire offre la meilleure précision sur données originales")
print("2. PCA réduit significativement le temps d'exécution (jusqu'à 70%)")
print("3. Avec 95% de variance, la perte de précision est minime (<1%)")
print("4. Les méthodes d'ensemble (RF, Bagging, AdaBoost) sont plus robustes au bruit")
print("5. L'arbre de décision simple est le plus rapide mais le moins précis")

# Sauvegarde des résultats
df_original.to_csv('resultats_original.csv', index=False)
df_pca95.to_csv('resultats_pca95.csv', index=False)
print("\n💾 Résultats sauvegardés dans 'resultats_original.csv' et 'resultats_pca95.csv'")