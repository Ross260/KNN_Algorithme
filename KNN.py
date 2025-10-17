import math
from collections import Counter
import matplotlib.pyplot as plt

coordonnees = {
    "1": {"x": 1, "y": 3, "classe": "A"},
    "2": {"x": 6, "y": 5, "classe": "B"},
    "3": {"x": 8, "y": 3, "classe": "B"},
    "4": {"x": 2, "y": 4, "classe": "A"},
    "5": {"x": 6, "y": 3, "classe": ""},
    "6": {"x": 2, "y": 2, "classe": ""},
    "7": {"x": 8, "y": 1, "classe": ""},
    "8": {"x": 4, "y": 3, "classe": ""},
    "9": {"x": 4, "y": 4, "classe": ""},
    "10": {"x": 5, "y": 2, "classe": ""},
    "11": {"x": 7, "y": 4, "classe": ""},
    "12": {"x": 3, "y": 1, "classe": ""},
    "13": {"x": 8, "y": 5, "classe": ""},
    "14": {"x": 3, "y": 2, "classe": ""}
}

# ALGORITHME KNN AVEC AFFICHAGE DES GRAPHIQUE POUR LA VISUALISATION

"""
    Déroulé 

    -> Préparer les données
    -> Fournir le k
    -> Fournir le point de départ à travailler avec jusqu'à la fin
    -> caluler le(s) distance(s) en fonction du k
    -> prendre la plus petite si k > 2
    -> recupérer la classe qui ressort (ou ressort le plus de fois en fonction du k fourni)
    -> le point qu'on traite prends cette classe
    -> mettre à jour la structure de données 
"""


def distance_euclidienne(vec1, vec2):
    """Calcule la distance euclidienne entre deux points (x, y)."""
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(vec1, vec2)))

def trouver_voisins(point, coordonnees, k):
    distances = []
    for cle, data in coordonnees.items():
        if data["classe"]:  # On ne compare qu’avec les points déjà classés
            dist = distance_euclidienne(
                (point["x"], point["y"]), (data["x"], data["y"])
            )
            distances.append((cle, dist, data["classe"]))
    # print("liste des distances eucli : " + str(distances))

    # Trier les distances par ordre croissant (ici en fonctoin des distances euclidiennes)
    distances.sort(key=lambda x: x[1]) # le (key=lambda x:) sert à spécifier sur quelle valeur on veut établir le trie

    # Prendre les k plus proches
    return distances[:k]

def determiner_classe(voisins):
    classes = [v[2] for v in voisins] # recupération de la listes des classe(position 2: index 2) contenu dans cette liste du tuple
    compteur = Counter(classes)
    classe_majoritaire = compteur.most_common(1)[0][0] # most_common(1) a un retour comme celui ci [("A", 2)] où A la classe et 2 le nombre de fois qu'il apparait
    return classe_majoritaire

def afficher_points(coordonnees, titre="Visualisation KNN"):
    plt.figure(figsize=(7, 5))
    # plt.style.use("dark_background")

    # Points de classe A et B
    for cle, val in coordonnees.items():
        x, y, c = val["x"], val["y"], val["classe"]
        if c == "A":
            plt.scatter(x, y, color="violet", s=100)
            plt.text(x + 0.05, y, f"{cle}A", fontsize=9)
        elif c == "B":
            plt.scatter(x, y, color="cyan", s=100)
            plt.text(x + 0.05, y, f"{cle}B", fontsize=9)
        else:
            plt.scatter(x, y, color="gray", s=100)
            plt.text(x + 0.05, y, f"{cle}?", fontsize=9)

    plt.grid(True, linestyle=":", color="limegreen", alpha=0.4)
    plt.title(titre)
    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend(["Classe A", "Classe B"], loc="upper left")
    plt.show()

def appliquer_knn(coordonnees, k):
    for cle, point in coordonnees.items():
        # On ne reclassifie que les points sans classe
        # ici (exple) : cle = 3 , point = {"x": 8, "y": 3, "classe": "B"}
        if not point["classe"]:
            voisins = trouver_voisins(point, coordonnees, k)
            # print("Voisin: ",voisins)
            classe_predite = determiner_classe(voisins)
            point["classe"] = classe_predite
            print(f"Point {cle} ({point['x']}, {point['y']}) -> Classe prédite : {classe_predite}")

            # Affichage du graphe à chaque classification
            afficher_points(coordonnees, titre=f"Après classification du point {cle}")

    return coordonnees


# ===Exécution du programme===

k = 3  # Fournir le k
coordonnees = appliquer_knn(coordonnees, k)

print("\nStructure mise à jour :")
for cle, val in coordonnees.items():
    print(f"{cle}: ({val['x']}, {val['y']}) -> {val['classe']}")
