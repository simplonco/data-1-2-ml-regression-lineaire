---
title: "1.2 ML - Régression linéaire - Solution"
description: "Introduction à la régression linéaire simple et multiple avec scikit-learn : fit(), predict() et score()."
show_toc: true
parent: "1.2 ML - Régression linéaire"
---

Voici une solution pour chaque exercice du [notebook du challenge](https://colab.research.google.com/github/simplonco/data-1-2-ml-regression-lineaire/blob/main/challenge.ipynb). Ce n'est pas la seule possible : si tu obtiens les mêmes modèles et les mêmes graphiques, ton code est tout aussi valable !

## Chargement des données

```python
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import seaborn as sns

link = "https://raw.githubusercontent.com/simplonco/data-1-2-ml-regression-lineaire/main/data/weather2019.csv"
df_weather = pd.read_csv(link)
df_weather = df_weather.iloc[:, [0, 1, 2, -4]]

print(df_weather.shape)
# (365, 4)
print(df_weather.columns.tolist())
# ['DATE', 'MAX_TEMPERATURE_C', 'MIN_TEMPERATURE_C', 'SUNHOUR']
```

## Afficher un regplot

> Affiche un regplot avec Seaborn pour montrer une régression linéaire entre les heures d'ensoleillement (`SUNHOUR`) sur l'axe des X et la température maximale (`MAX_TEMPERATURE_C`) sur l'axe des Y.

```python
sns.regplot(data=df_weather, x="SUNHOUR", y="MAX_TEMPERATURE_C")
plt.title("Température maximale en fonction des heures d'ensoleillement")
plt.show()
```

Le regplot trace le nuage de points et la droite de régression linéaire calculée par Seaborn. C'est cette même droite que scikit-learn va calculer dans la suite.

## Entraîner le modèle

> Lis les commentaires et exécute le code fourni.

```python
from sklearn.linear_model import LinearRegression

X = df_weather[['SUNHOUR']]
y = df_weather['MAX_TEMPERATURE_C']

modelLR = LinearRegression().fit(X, y)
```

## Explorer le modèle

```python
print("coefficient :", modelLR.coef_)
# coefficient : [1.28422116]
print("intercept :", modelLR.intercept_)
# intercept : 4.847295355719...
```

L'équation de la droite est donc environ : `MAX_TEMPERATURE_C = 1.284 × SUNHOUR + 4.847`. Chaque heure d'ensoleillement supplémentaire augmente la température maximale prédite d'environ 1,3 °C.

## Prédire pour une valeur

> Prédis la `MAX_TEMPERATURE_C` pour une valeur de `SUNHOUR` = 10.

```python
print("By hand :", modelLR.coef_ * 10 + modelLR.intercept_)
# By hand : [17.68950691]
print("Scikit-Learn :  ", modelLR.predict([[10]]))
# Scikit-Learn :   [17.68950691]
```

Les deux calculs donnent le même résultat : `predict()` applique simplement l'équation `aX + b`.

Scikit-learn affiche peut-être l'avertissement `X does not have valid feature names, but LinearRegression was fitted with feature names`. Il est sans gravité : le modèle a été entraîné avec un DataFrame (qui a un nom de colonne, `SUNHOUR`) et tu lui donnes une simple liste. Pour l'éviter, tu peux écrire `modelLR.predict(pd.DataFrame({'SUNHOUR': [10]}))`.
{:.alert-info}

## Prédictions pour plusieurs valeurs (une Série)

> Prédis la température maximale pour toute la colonne `SUNHOUR` et stocke le résultat dans une nouvelle colonne `predict`.

```python
df_weather['predict'] = modelLR.predict(df_weather[['SUNHOUR']])

print(df_weather.head())
```

Sortie :

```text
         DATE  MAX_TEMPERATURE_C  MIN_TEMPERATURE_C  SUNHOUR    predict
0  2019-01-01                  9                  4      5.1  11.396823
1  2019-01-02                  8                  5      8.7  16.020019
2  2019-01-03                  6                  0      8.7  16.020019
3  2019-01-04                  5                 -1      5.1  11.396823
4  2019-01-05                  6                 -1      8.7  16.020019
```

## Visualisations

> Crée un graphique de dispersion combiné : `SUNHOUR` en X, `MAX_TEMPERATURE_C` en points bleus et `predict` en points rouges en Y.

```python
sns.scatterplot(data=df_weather, x="SUNHOUR", y="MAX_TEMPERATURE_C", color="blue", label="réel")
sns.scatterplot(data=df_weather, x="SUNHOUR", y="predict", color="red", label="prédit")
plt.title("Température maximale en fonction des heures d'ensoleillement")
plt.legend()
plt.show()
```

Les points rouges sont alignés sur une droite : c'est la droite de régression.

> Crée un deuxième graphique de dispersion combiné : `DATE` en X, `MAX_TEMPERATURE_C` en points bleus et `predict` en points rouges en Y.

```python
# Les dates sont des chaînes de caractères : on les convertit pour avoir un axe chronologique lisible
df_weather['DATE'] = pd.to_datetime(df_weather['DATE'])

sns.scatterplot(data=df_weather, x="DATE", y="MAX_TEMPERATURE_C", color="blue", label="réel")
sns.scatterplot(data=df_weather, x="DATE", y="predict", color="red", label="prédit")
plt.title("Température maximale au fil de l'année 2019")
plt.legend()
plt.show()
```

**Ça ne semble pas linéaire ! Et pourtant, ça l'est...** Le modèle est linéaire par rapport à `SUNHOUR`, pas par rapport à la date. Comme les heures d'ensoleillement varient d'un jour à l'autre, les prédictions rouges suivent ces variations au fil de l'année. On voit aussi qu'elles collent assez mal à la réalité : les heures d'ensoleillement seules expliquent mal la température maximale.

## Prédictions sur une colonne plus corrélée

> Refais les mêmes étapes pour obtenir une nouvelle colonne `predict2`, en prédisant `MAX_TEMPERATURE_C` à partir de `MIN_TEMPERATURE_C`.

```python
X = df_weather[['MIN_TEMPERATURE_C']]
y = df_weather['MAX_TEMPERATURE_C']

modelLR2 = LinearRegression().fit(X, y)

print("coefficient :", modelLR2.coef_)
# coefficient : [1.22274205]
print("intercept :", modelLR2.intercept_)
# intercept : 5.689031214578...

# Prédiction pour une température minimale de 10 °C
print("By hand :", modelLR2.coef_ * 10 + modelLR2.intercept_)
# By hand : [17.91645172]
print("Scikit-Learn :  ", modelLR2.predict([[10]]))
# Scikit-Learn :   [17.91645172]

# Prédictions pour toute la colonne
df_weather['predict2'] = modelLR2.predict(df_weather[['MIN_TEMPERATURE_C']])
```

Attention à bien utiliser les attributs du **nouveau** modèle dans le calcul manuel. Si tu écris `modelLR2.coef_ * 10 + modelLR.intercept_` (avec l'ordonnée à l'origine du premier modèle), tu obtiens `17.07` au lieu de `17.92`, et le calcul manuel ne correspond plus à `predict()`.
{:.alert-warning}

## Comparer les deux modèles

> Calcule le R² des deux modèles avec `score()` et compare-les.

On utilise la méthode `score()` vue dans la ressource :

```python
print(round(modelLR.score(df_weather[['SUNHOUR']], df_weather['MAX_TEMPERATURE_C']), 3))
# 0.477
print(round(modelLR2.score(df_weather[['MIN_TEMPERATURE_C']], df_weather['MAX_TEMPERATURE_C']), 3))
# 0.769
```

Le R² passe d'environ 0,48 à 0,77 : la température minimale explique bien mieux la température maximale que les heures d'ensoleillement.

## Scatterplot 1

> `MIN_TEMPERATURE_C` en X, `MAX_TEMPERATURE_C` en points bleus et `predict2` en points rouges en Y.

```python
sns.scatterplot(data=df_weather, x="MIN_TEMPERATURE_C", y="MAX_TEMPERATURE_C", color="blue", label="réel")
sns.scatterplot(data=df_weather, x="MIN_TEMPERATURE_C", y="predict2", color="red", label="prédit")
plt.title("Température maximale en fonction de la température minimale")
plt.legend()
plt.show()
```

## Scatterplot 2

> `DATE` en X, `MAX_TEMPERATURE_C` en points bleus et `predict2` en points rouges en Y.

```python
sns.scatterplot(data=df_weather, x="DATE", y="MAX_TEMPERATURE_C", color="blue", label="réel")
sns.scatterplot(data=df_weather, x="DATE", y="predict2", color="red", label="prédit")
plt.title("Température maximale au fil de l'année 2019")
plt.legend()
plt.show()
```

Cette fois, les prédictions rouges suivent bien le cycle des saisons et restent proches des valeurs réelles : c'est la traduction visuelle d'un meilleur R².
