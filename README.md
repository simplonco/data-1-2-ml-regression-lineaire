---
title: "1.2 ML - Régression linéaire"
description: "Introduction à la régression linéaire simple et multiple avec scikit-learn : fit(), predict() et score()."
show_toc: true
---

## Introduction

La régression linéaire est l'un des algorithmes les plus fondamentaux et les plus utilisés en apprentissage automatique et en statistiques. Elle permet de modéliser la relation entre une variable dépendante (ou cible) et une ou plusieurs variables indépendantes (ou caractéristiques) **en supposant que cette relation soit linéaire**.

**Concept clé** :  
La régression linéaire cherche à trouver la "meilleure" droite (ou hyperplan en plusieurs dimensions) qui passe au plus près de l'ensemble des points de données. Cette droite peut ensuite être utilisée pour prédire de nouvelles valeurs.
{:.alert-info}

![](images/regression-lineaire.png)

## Objectifs

- ✅ Comprendre les principes de la régression linéaire simple et multiple
- ✅ Maîtriser l'utilisation de scikit-learn pour l'implémentation des modèles de régression
- ✅ Apprendre à évaluer la performance des modèles de régression
- ✅ Mettre en pratique ces concepts à travers des exemples concrets

## Pré-requis

Avoir validé la ressource suivante :

[Voir la ressource "1.1 ML - Introduction au Machine Learning"](https://simplonco.github.io/data-1-1-ml-introduction-au-machine-learning/)

## 1. Scikit-learn : la boîte à outils ultime pour le Machine Learning

**Scikit-learn** est une bibliothèque Python open-source qui fournit des outils simples et efficaces pour l'analyse prédictive des données. Elle inclut de nombreux algorithmes de classification, régression et clustering ainsi que des outils pour la préparation des données, l'évaluation de modèle, etc.

![](images/logo-scikit-learn.png)

**Pourquoi utiliser scikit-learn ?**

- Interface cohérente et bien documentée
- Grande variété d'algorithmes disponibles
- Excellente intégration avec l'écosystème Python (NumPy, Pandas, Matplotlib)
- Communauté active et nombreuses ressources disponibles
- Performances optimisées pour les calculs scientifiques

## 2. Les fonctions essentielles de scikit-learn

Le fonctionnement de scikit-learn repose sur quelques fonctions fondamentales : `fit()`, `predict()` et `score()`. Comprendre ces fonctions est essentiel pour utiliser efficacement la bibliothèque.

### 2.1 Création d'un modèle

La première étape consiste à créer une instance de la classe correspondant à l'algorithme que tu souhaites utiliser. Dans le cas de la régression linéaire, il s'agit de la classe `LinearRegression`.

```python
from sklearn.linear_model import LinearRegression

# Création d'un objet de régression linéaire
model = LinearRegression()
```

### 2.2 La fonction `fit()`

La fonction `fit()` est utilisée pour **entraîner** le modèle sur un ensemble de données. Durant cette étape, le modèle va apprendre les relations entre les features X et les valeurs cibles y.

C'est lors de cette phase que le modèle détermine les paramètres optimaux (comme les coefficients de la droite de régression) qui permettront de faire les meilleures prédictions possibles.

```python
# Entraînement d'un modèle sur des données d'apprentissage
X = ...  # Tes données d'entrée (caractéristiques)
y = ...  # Ta colonne de valeurs cibles

model.fit(X, y)
```

**Attention au format des données !**  
Scikit-learn attend des données d'entrée sous une forme spécifique :
{:.alert-warning}

- Une matrice bidimensionnelle pour les features (X)
- Pas de valeurs manquantes (ni dans X, ni dans y)

Si ton jeu de données ne contient qu'une seule feature, tu devras le transformer en matrice 2D avec `reshape` :

- `X.reshape(-1, 1)` : Transforme un array 1D en une matrice 2D avec une seule colonne
- `X.reshape(1, -1)` : Transforme un array 1D en une matrice 2D avec une seule ligne

Cette mise en forme est nécessaire tant pour `fit()` que pour `predict()`.

### 2.3 La fonction `predict()`

Une fois le modèle entraîné, la fonction `predict()` permet de faire des **prédictions** sur de nouvelles données. Le modèle utilise les paramètres déterminés lors de la phase d'entraînement pour estimer les valeurs cibles correspondantes.

```python
import numpy as np

# Faire des prédictions sur de nouvelles données
X_new = np.array([34, 67, 99])  # Nouvelles données d'entrée

# Pense à remodeler les données si nécessaire
X_new = X_new.reshape(-1, 1)

# Obtention des prédictions
y_pred = model.predict(X_new)
```

### 2.4 La fonction `score()`

La fonction `score()` permet d'**évaluer la performance** du modèle sur un ensemble de données. Pour les modèles de régression, elle renvoie le coefficient de détermination R² qui mesure la qualité de l'ajustement du modèle.

![](images/coefficient-r2.png)

**Le coefficient R²** :

- Varie généralement entre 0 et 1 (peut être négatif dans certains cas)
- R² = 1 : Le modèle explique parfaitement la variabilité des données
- R² = 0 : Le modèle n'explique pas mieux les données que la simple moyenne
- R² < 0 : Le modèle est moins performant que la simple moyenne (possible sur des données de test)

En pratique, un R² supérieur à 0.7 est souvent considéré comme bon, mais cela dépend fortement du domaine d'application.

```python
# Évaluer la performance du modèle sur les données de test
X_test = ...  # Tes données de test (features)
y_test = ...  # Tes valeurs cibles de test

score = model.score(X_test, y_test)
print(f"Le R² de mon modèle est de {score*100:.2f}%")
```

**Conseil pratique** : La documentation officielle de scikit-learn est une excellente ressource pour comprendre en détail le fonctionnement de ces fonctions. N'hésite pas à la consulter régulièrement !

## 3. Régression linéaire simple

Une régression linéaire est dite **simple** lorsqu'elle utilise une seule variable indépendante (feature) pour prédire la variable dépendante (target). Le modèle recherche alors l'équation de la droite de régression qui s'ajuste le mieux aux données.

**Équation de la régression linéaire simple** :  
y = β₀ + β₁x + ε

Où :

- y est la variable à prédire
- x est la variable explicative
- β₀ est l'ordonnée à l'origine (intercept)
- β₁ est le coefficient directeur (pente)
- ε est le terme d'erreur

**Illustration graphique** :

![](images/regression-lineaire-simple.png)

Dans ce graphique :

- Les points bleus représentent les données observées
- La ligne rouge représente la droite de régression (y = β₀ + β₁x)
- β₀ est le point où la droite coupe l'axe des y (quand x = 0)
- β₁ détermine l'inclinaison de la droite (une augmentation de 1 unité en x produit une augmentation de β₁ unités en y)
- Les lignes verticales vertes représentent les erreurs (ε) entre les valeurs observées et les valeurs prédites par le modèle
- L'algorithme de régression cherche à minimiser la somme des carrés de ces erreurs

Voici un exemple complet d'implémentation d'une régression linéaire simple avec scikit-learn :

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Création de données simulées avec une relation linéaire
nombre_valeurs = 200
X = np.linspace(0, 10, nombre_valeurs).reshape(-1, 1)  # Reshape pour obtenir une matrice 2D
y = 2*X + 1 + np.random.randn(nombre_valeurs, 1)  # y = 2x + 1 + bruit aléatoire

# Affichage du coefficient de corrélation de Pearson
df = pd.DataFrame({"X": X.flatten(), "y": y.flatten()})
correlation = df.corr().iloc[0, 1]
print(f"La corrélation de Pearson entre X et y est de {correlation:.3f}")

# Visualisation des données
plt.figure(figsize=(10, 6))
plt.scatter(X, y, alpha=0.6, label="Données")
plt.title("Relation entre X et y")
plt.xlabel("Variable X")
plt.ylabel("Variable y")

# Création et entraînement du modèle
model = LinearRegression()
model.fit(X, y)

# Affichage des paramètres du modèle
print(f"Coefficient directeur (pente) : {model.coef_[0][0]:.3f}")
print(f"Ordonnée à l'origine : {model.intercept_[0]:.3f}")
print(f"Équation de la droite : y = {model.coef_[0][0]:.3f}x + {model.intercept_[0]:.3f}")

# Évaluation du modèle
r2 = model.score(X, y)
print(f"Coefficient de détermination (R²) : {r2:.3f}")

# Prédiction pour une nouvelle valeur
valeur_test = 12
prediction = model.predict([[valeur_test]])[0][0]
print(f"Prédiction pour X = {valeur_test} : y = {prediction:.3f}")

# Ajout de la droite de régression au graphique
X_plot = np.linspace(0, 12, 100).reshape(-1, 1)
y_plot = model.predict(X_plot)
plt.plot(X_plot, y_plot, color='red', linewidth=2, label="Droite de régression")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()
```

Les données étant tirées au hasard (`np.random.randn`), les valeurs affichées seront légèrement différentes chez toi : la pente reste proche de 2 et l'ordonnée à l'origine proche de 1.
{:.alert-info}

![](images/regression-lineaire-simple-exemple.png)

**Interprétation des résultats** :

- Le coefficient directeur (pente) indique comment la variable y change en moyenne lorsque x augmente d'une unité.
- L'ordonnée à l'origine représente la valeur moyenne de y lorsque x est égal à zéro.
- Le R² nous indique la proportion de la variance de y qui est expliquée par le modèle.

## 4. Régression linéaire multiple

Une régression linéaire est dite **multiple** lorsqu'elle utilise plusieurs variables indépendantes (features) pour prédire la variable dépendante. Le modèle recherche alors un hyperplan dans un espace à plusieurs dimensions.

**Équation de la régression linéaire multiple** :  
y = β₀ + β₁x₁ + β₂x₂ + ... + βₙxₙ + ε

Où :

- y est la variable à prédire
- x₁, x₂, ..., xₙ sont les variables explicatives
- β₀, β₁, β₂, ..., βₙ sont les coefficients du modèle
- ε est le terme d'erreur

**Illustration graphique** :

![](images/regression-lineaire-multiple.png)

Dans ce graphique (cas simplifié avec 2 variables explicatives) :

- L'axe vertical représente la variable y à prédire
- Les deux autres axes représentent les variables explicatives x₁ et x₂
- Le plan bleu représente le modèle de régression linéaire multiple
- β₀ est l'ordonnée à l'origine (valeur de y quand toutes les variables x sont nulles)
- β₁ et β₂ représentent l'impact de chaque variable sur y (une augmentation d'une unité de x₁ entraîne une variation de β₁ unités de y, si toutes les autres variables restent constantes)
- Les tiges verticales représentent les erreurs (ε) entre les points observés et le plan de régression
- Avec plus de 2 variables explicatives, le modèle devient un hyperplan dans un espace à n+1 dimensions

Voici un exemple d'implémentation d'une régression linéaire multiple.

Cet exemple utilise `train_test_split()`, qui sépare les données en un jeu d'entraînement (ici 70 % des lignes) et un jeu de test (30 %) : le modèle apprend sur le premier, puis il est évalué sur le second, qu'il n'a jamais vu. Tu verras pourquoi c'est indispensable, et comment bien l'utiliser, dans la ressource 1.3.
{:.alert-info}

```python
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# Chargement d'un jeu de données d'accidents de voiture
accidents = sns.load_dataset("car_crashes")

# Sélection des features et de la target
X = accidents[["speeding", "alcohol", "not_distracted", "no_previous"]]
y = accidents["total"]

# Division des données en ensembles d'entraînement et de test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Création et entraînement du modèle
model = LinearRegression()
model.fit(X_train, y_train)

# Affichage des coefficients du modèle
coefficients = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': model.coef_
})
print("Coefficients du modèle :")
print(coefficients)
print(f"Ordonnée à l'origine : {model.intercept_:.3f}")

# Prédictions sur l'ensemble de test
y_pred = model.predict(X_test)

# Évaluation du modèle
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"Erreur quadratique moyenne : {mse:.3f}")
print(f"Coefficient de détermination (R²) : {r2:.3f}")

# Visualisation des prédictions vs valeurs réelles
plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred, alpha=0.6)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2)
plt.title("Prédictions vs Valeurs réelles")
plt.xlabel("Valeurs réelles")
plt.ylabel("Prédictions")
plt.grid(True, alpha=0.3)
plt.show()
```

`mean_squared_error(y_test, y_pred)` calcule l'erreur quadratique moyenne (MSE, vue dans la ressource 1.1). `r2_score(y_test, y_pred)` donne le même résultat que `model.score(X_test, y_test)` : c'est simplement une autre façon d'obtenir le R².

**Points importants à noter** :

- En régression multiple, il n'est pas nécessaire de remodeler les données avec `reshape()` car les features forment déjà une matrice 2D (plusieurs colonnes).
- L'interprétation des coefficients est plus complexe : chaque coefficient représente la variation moyenne de y lorsque la feature correspondante augmente d'une unité **et que toutes les autres features restent constantes**.
- Il est essentiel de vérifier la multicolinéarité (forte corrélation entre les variables explicatives) qui peut affecter la stabilité et l'interprétation du modèle.
{:.alert-warning}

## 5. Évaluation des connaissances

**Teste tes connaissances** :  
Ce quiz te permettra de vérifier ta compréhension des concepts fondamentaux de la régression linéaire et de l'utilisation de scikit-learn.

{% capture quiz_data %}
[{"question": "Qu'est-ce que la régression linéaire ?", "options": ["Un algorithme qui modélise la relation linéaire entre des variables indépendantes et une variable dépendante", "Un algorithme qui classe des données en catégories", "Une technique de réduction de dimensionnalité"], "correct": 0}, {"question": "Dans scikit-learn, quelle fonction est utilisée pour entraîner un modèle ?", "options": ["learn()", "fit()", "train()"], "correct": 1}, {"question": "Quelle est la différence entre la régression linéaire simple et multiple ?", "options": ["La régression simple est plus précise que la régression multiple", "La régression simple peut seulement prédire des valeurs binaires", "La régression simple utilise une seule variable explicative, tandis que la régression multiple en utilise plusieurs"], "correct": 2}, {"question": "Quelle méthode d'un modèle scikit-learn permet d'obtenir le coefficient de détermination (R²) d'un modèle ?", "options": ["score()", "evaluate()", "r2_score()"], "correct": 0}, {"question": "Si ton modèle de régression a un R² de 0.85, cela signifie que :", "options": ["85% des prédictions sont exactes", "Le modèle explique 85% de la variance de la variable cible", "Le modèle a une précision de 85%"], "correct": 1}, {"question": "Pourquoi faut-il utiliser reshape(-1, 1) sur un tableau NumPy à une dimension avant de l'utiliser avec scikit-learn ?", "options": ["Pour trier les données dans l'ordre croissant", "Pour normaliser les données entre 0 et 1", "Parce que scikit-learn attend des données sous forme de matrice 2D, même avec une seule feature"], "correct": 2}, {"question": "Dans une régression linéaire multiple, comment interpréter le coefficient d'une feature ?", "options": ["Il représente la variation moyenne de la variable cible lorsque cette feature augmente d'une unité et que toutes les autres restent constantes", "Il représente l'importance relative de cette feature par rapport aux autres", "Il indique la corrélation entre cette feature et la variable cible"], "correct": 0}, {"question": "Comment diviser tes données en ensembles d'entraînement et de test avec scikit-learn ?", "options": ["En utilisant divide_data()", "En utilisant train_test_split()", "En utilisant data_split()"], "correct": 1}]
{% endcapture %}
{% include quiz.html data=quiz_data %}

## 6. Conclusion et ressources

La régression linéaire est une technique fondamentale en Machine Learning qui constitue souvent le premier pas dans l'apprentissage de la modélisation prédictive. Malgré sa simplicité, elle reste un outil puissant et interprétable qui peut servir de base à des modèles plus complexes.

Dans les prochaines ressources, nous explorerons d'autres algorithmes de Machine Learning et approfondirons nos connaissances sur l'évaluation et l'optimisation des modèles.

**Ressources pour approfondir** :

- [Documentation officielle de scikit-learn sur la régression linéaire](https://scikit-learn.org/stable/modules/linear_model.html#ordinary-least-squares)
- [Cours en ligne "Machine Learning" d'Andrew Ng sur Coursera](https://www.coursera.org/learn/machine-learning)
- [Introduction à la régression linéaire avec Python](https://realpython.com/linear-regression-in-python/)

## 7. Challenge

**Mets en pratique ce que tu as appris !**

Pour consolider tes connaissances, relève le défi proposé dans le notebook suivant : [1.2 ML - Régression linéaire simple (univariée)](https://colab.research.google.com/github/simplonco/data-1-2-ml-regression-lineaire/blob/main/challenge.ipynb)

Crée une copie du notebook et travaille sur les exercices proposés.

**Conseils pour réussir le challenge** :

- Prends le temps de bien comprendre les données avant de commencer à modéliser
- Visualise les relations entre les variables pour choisir le type de régression approprié
- N'oublie pas de vérifier la qualité de ton modèle à l'aide de métriques adaptées
- Compare les performances des différents modèles
- Interprète les résultats et tires-en des conclusions pertinentes

Tu trouveras aussi tous les exercices du notebook ci-dessous. Commence par exécuter ce code, qui charge les données météo de 2019 et ne garde que 4 colonnes (`DATE`, `MAX_TEMPERATURE_C`, `MIN_TEMPERATURE_C` et `SUNHOUR`) :

```python
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import seaborn as sns

link = "https://raw.githubusercontent.com/simplonco/data-1-2-ml-regression-lineaire/main/data/weather2019.csv"
df_weather = pd.read_csv(link)
df_weather = df_weather.iloc[:, [0, 1, 2, -4]]
df_weather
```

### Afficher un regplot

Affiche un regplot avec Seaborn pour montrer une régression linéaire entre les heures d'ensoleillement (`SUNHOUR`) sur l'axe des X et la température maximale (`MAX_TEMPERATURE_C`) sur l'axe des Y.

### Entraîner le modèle

Pour cette partie, tu n'as qu'à lire les commentaires et exécuter le code ci-dessous :

```python
# Scikit-Learn peut trouver les coefficients de la régression linéaire
from sklearn.linear_model import LinearRegression

# Tout d'abord, tu dois définir 2 séries :
# X-axis : la colonne corrélée, ici ce sont les heures d'ensoleillement
X = df_weather[['SUNHOUR']]

# Y-axis : la colonne à prédire, donc ici la température maximale
y = df_weather['MAX_TEMPERATURE_C']

# Pourquoi "X" est en majuscule et "y" en minuscule ? Par convention : X est une matrice
# (un DataFrame à 2 dimensions, d'où les doubles crochets), y est une seule colonne (une Series).

# Pour entraîner un modèle de machine learning (ici, il trouvera l'équation de la régression linéaire),
# il suffit de lancer la méthode ".fit".
modelLR = LinearRegression().fit(X, y)
```

### Explorer le modèle

```python
# Ton modèle est entraîné, il possède désormais certains attributs.
# Coefficient : c'est le "a" dans ton équation "aX + b"
print("coefficient :", modelLR.coef_)

# Intercept : c'est le "b" dans ton équation "aX + b"
print("intercept :", modelLR.intercept_)
```

### Prédire pour une valeur

On va prédire la `MAX_TEMPERATURE_C` pour une valeur de `SUNHOUR` = 10 :

```python
# Tu peux "prédire" la température maximale à partir des heures d'ensoleillement
# Par exemple, essayons avec 10 heures d'ensoleillement

# Calcul manuel :
print("By hand :", modelLR.coef_ * 10 + modelLR.intercept_)

# Avec une fonction de Scikit-Learn :
print("Scikit-Learn :  ", modelLR.predict([[10]]))
```

### Prédictions pour plusieurs valeurs (une Série)

Prédis la température maximale pour toute la colonne `SUNHOUR` de ton DataFrame, et stocke le résultat dans une nouvelle colonne `predict` du DataFrame.

Tu devras préciser ta colonne avec une double paire de crochets, comme ceci : `df[['your_column']]`. Pourquoi ? Comme pour `fit()`, scikit-learn attend une matrice à 2 dimensions (revois « Attention au format des données ! » plus haut).

```python
modelLR.predict(df_weather[['SUNHOUR']])
```

Tu peux maintenant prédire la température maximale à partir de n'importe quelle valeur des heures d'ensoleillement (`SUNHOUR`). Ta prédiction est stockée dans une colonne, et tu peux la visualiser.

### Visualisations

Crée un graphique de dispersion combiné :

- Axe X : heures d'ensoleillement (`SUNHOUR`)
- Axe Y : températures maximales (`MAX_TEMPERATURE_C`) en points bleus et `predict` en points rouges.

Ta prédiction est stockée dans un DataFrame. Tu peux donc visualiser tes prédictions sans la colonne "source" (`SUNHOUR`). Crée un deuxième graphique de dispersion combiné :

- Axe X : `DATE`
- Axe Y : températures maximales (`MAX_TEMPERATURE_C`) en points bleus et `predict` en points rouges.

**Ça ne semble pas linéaire ! Et pourtant, ça l'est...**

### Prédictions sur une colonne plus corrélée

Refais les mêmes étapes (entraînement, exploration du modèle, prédiction pour une valeur, prédictions pour toute la colonne) pour obtenir une nouvelle colonne `predict2`. Ton objectif est de prédire `MAX_TEMPERATURE_C` à partir de la colonne `MIN_TEMPERATURE_C`.

### Comparer les deux modèles

Calcule le R² des deux modèles avec `score()` et compare-les. Quelle variable explique le mieux la température maximale ?

### Scatterplot 1

- Axe X : température minimale (`MIN_TEMPERATURE_C`)
- Axe Y : température maximale (`MAX_TEMPERATURE_C`) en points bleus et `predict2` en points rouges.

### Scatterplot 2

- Axe X : `DATE`
- Axe Y : températures maximales (`MAX_TEMPERATURE_C`) en points bleus et `predict2` en points rouges.

### Critères de réussite

- Tu as correctement implémenté les deux régressions linéaires simples (à partir de `SUNHOUR` puis de `MIN_TEMPERATURE_C`)
- Tu as analysé et interprété les résultats de tes modèles
- Tu as comparé le R² des deux modèles et tu sais dire lequel est le meilleur
- Tu as respecté les bonnes pratiques de modélisation

---

[Voir la solution](solution){:.alert-info}
