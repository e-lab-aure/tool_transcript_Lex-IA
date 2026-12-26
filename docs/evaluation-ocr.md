# Mesure des moteurs de lecture des sous-titres incrustés

Mesure faite le 26/12/2026 sur ce PC (RTX 4090, LEX-IA lancé à côté), avec
`tools/evaluate_ocr.py`, zone `bas` (moitié basse de l'image), 10 images par
seconde, seules les images qui changent étant lues.

## Vidéos

| Vidéo | Langue | Format | Sous-titres |
|---|---|---|---|
| https://www.youtube.com/shorts/XR-QCIZaJtc (112 s) | FR | 720x1280 | 2 à 4 mots, mot prononcé surligné, mots à venir en grisé, beaucoup de texte de décor (documents, chiffres) |
| https://www.youtube.com/shorts/pBJS4PscRLA (61 s) | FR | 720x1280 | capitales sur deux lignes, mots clés en jaune, tee-shirt "PARIS" derrière |
| https://www.youtube.com/shorts/zJzr3WJrtkE (60 s) | EN | 720x1280 | encarts noirs façon TikTok, texte stable plusieurs secondes |

Pour chaque vidéo, 15 instants répartis sur toute la durée ont été lus à l'œil
sur l'image, puis comparés au sous-titre que chaque moteur donne à cet instant.

## Moteurs

- **EasyOCR 1.7.2** (PyTorch, déjà installé), modèles `fr` et `en`.
- **PaddleOCR PP-OCRv6** par RapidOCR 3.10.1 et ONNX Runtime GPU 1.23.2 :
  détection et reconnaissance multilingues (français et anglais compris).
- **PaddleOCR PP-OCRv5 latin** : même détection PP-OCRv6, reconnaissance
  PP-OCRv5 propre aux langues latines.

## Résultats

Exact : texte identique sans casse ni ponctuation. Inclus : le sous-titre est
lu juste, mais du texte de décor s'y ajoute.

| Vidéo | Moteur | Exact | Inclus | Faux | Lecture | Mémoire GPU |
|---|---|---|---|---|---|---|
| XR (FR) | EasyOCR | 1 | 6 | 8 | 29,0 s | +860 Mio |
| XR (FR) | PP-OCRv6 | 1 | 6 | 8 | 39,0 s | +972 Mio |
| XR (FR) | PP-OCRv5 latin | 1 | 7 | 7 | 31,5 s | +805 Mio |
| pBJS4 (FR) | EasyOCR | 0 | 6 | 9 | 8,1 s | +860 Mio |
| pBJS4 (FR) | PP-OCRv6 | 0 | 8 | 7 | 12,8 s | +798 Mio |
| pBJS4 (FR) | PP-OCRv5 latin | 0 | 9 | 6 | 11,0 s | +787 Mio |
| zJzr (EN) | EasyOCR | 4 | 6 | 5 | 23,7 s | +867 Mio |
| zJzr (EN) | PP-OCRv6 | 13 | 0 | 2 | 25,3 s | +929 Mio |
| zJzr (EN) | PP-OCRv5 latin | 13 | 0 | 2 | 20,8 s | +794 Mio |

Toutes les vidéos se lisent deux à cinq fois plus vite que leur durée ; le
chargement du moteur prend 2 s (PaddleOCR) à 4 s (EasyOCR).

## Ce que montrent les erreurs

- **EasyOCR colle les mots et lit mal la ponctuation** : "ETGÉRER",
  "LEARN HOWTO BUDGETW", "doesnt", "moneylll" pour "money!!!". PaddleOCR rend
  "doesn't", "!!!" et les espaces justes dans presque tous les cas.
- **La plupart des "faux" ne sont pas des fautes de lecture mais du texte de
  décor** lu dans la même zone, et c'est vrai pour les trois moteurs : chiffres
  d'un calendrier, documents filmés ("Fait à Paris le 18/12/2026..."), lettres
  du tee-shirt "PARIS" ajoutées devant chaque sous-titre ("RIS", "BIs").
- Quelques instants tombent sur un changement de sous-titre : le moteur donne
  le sous-titre voisin, juste.
- Sur la vidéo anglaise, les mains qui bougent sous le texte font relire 94 % des
  images : la lecture reste plus rapide que la vidéo, mais l'économie attendue
  du repérage des changements disparaît sur ce genre de plan.

## Installation

- EasyOCR tire `torchvision` : installé depuis l'index CUDA 12.8 de PyTorch
  (`0.23.0+cu128`), pip prenant sinon une version pour processeur seul.
- ONNX Runtime GPU 1.32 exige CUDA 13 et retombe en silence sur le processeur.
  La version 1.23.2 vise CUDA 12 et réutilise les bibliothèques CUDA livrées
  avec PyTorch, à condition d'importer `torch` avant : aucune installation CUDA
  en plus.
- Aucune version de `constraints-windows.txt` n'a changé (comparaison de
  `pip freeze` avant et après, `pip check` sans erreur) ; seuls des paquets
  nouveaux s'ajoutent.
- Les modèles se téléchargent au premier usage : EasyOCR depuis GitHub,
  PaddleOCR depuis ModelScope avec vérification SHA256 par RapidOCR.

## Conclusion

PaddleOCR lit nettement mieux les sous-titres stylisés (13 sur 15 exacts contre
4 sur 15 en anglais, mots et ponctuation justes en français), sans changer
aucune version figée : selon la règle de la conception, il est retenu.

Entre ses deux variantes, **PP-OCRv5 latin** est la plus rapide, la plus légère
et au moins aussi juste ; le français et l'anglais suffisent ici.

## Filtre du texte de décor

Le texte de décor reste le défaut le plus visible. Mesuré sur les morceaux lus
et leur position (grille de 10 x 10) :

- les lettres du tee-shirt "PARIS" reviennent au même endroit sur 76 à 90 % de la
  vidéo, en 5 à 19 apparitions séparées ("RIS", "AIS", "CAIS", "SIH") ;
- un vrai sous-titre qui revient dans l'histoire ("ton colis de", "situation
  financière") n'apparaît que 2 ou 3 fois ;
- un sous-titre stable comme "stop trying to look rich" reste 22 % de la vidéo,
  en une seule fois : la durée seule ne distingue pas le décor.

Règle retenue : un texte est du décor s'il couvre au moins la moitié de la vidéo
au même endroit, en au moins 5 apparitions séparées ; ses lectures voisines au
même endroit sont écartées avec lui.

| Vidéo | Exact avant | Exact après | Sous-titres avant | Après |
|---|---|---|---|---|
| XR (FR) | 1 | 1 | 142 | 142 |
| pBJS4 (FR) | 0 | 10 | 48 | 31 |
| zJzr (EN) | 13 | 13 | 6 | 6 |

Sur pBJS4, quatre des cinq instants restants tombent sur une image floue de
transition et le moteur rend un sous-titre juste ; le cinquième est lu tronqué
("RAS" pour "RASSURANTS"). Le décor de la vidéo XR (documents, chiffres) change
de scène en scène : le filtre ne le retire pas, et il reste dans le relevé.

EasyOCR et ses dépendances ont été désinstallés après la mesure ; le script ne
propose plus que les deux variantes de PaddleOCR.

## Filtre sur la hauteur du texte (essayé, écarté)

Idée : les sous-titres d'une vidéo gardent la même hauteur de lettres. On
écarte le texte nettement plus petit ou plus grand que la hauteur la plus
fréquente. Rejouée sur les lectures gardées des trois vidéos, avec les mêmes
15 moments de référence (zone `bas`) :

| Filtre (hauteur gardée / hauteur la plus fréquente) | XR-QCIZaJtc | pBJS4PscRLA | zJzr3WJrtkE |
|---|---|---|---|
| aucun (règles actuelles) | 1/15 | 10/15 | 13/15 |
| 0,65 à 1,5 | 2/15 | 10/15 | 13/15 |
| 0,6 à 2 | 1/15 | 10/15 | 13/15 |

Le filtre retire bien des chiffres et des noms isolés. Mais sur XR-QCIZaJtc,
le texte des documents filmés a la même taille que les sous-titres et reste.
Un moment de plus sur 15 ne justifie pas une règle de plus, et le filtre
risquerait d'écarter les mots mis en valeur en plus gros. Pour ce type de
vidéo, le relevé garde du texte de décor : le recouper avec la transcription
de l'audio reste le meilleur moyen de le trier.

Un filtre sur le centrage (garder le texte proche du milieu de l'image) a été
mesuré de la même façon : XR-QCIZaJtc passe de 1/15 à 4/15 en ne gardant que le
texte à moins de 8 % du centre, les deux autres vidéos ne changent pas. Il
reste plus de 130 sous-titres sur XR-QCIZaJtc, donc l'essentiel du décor, et
le filtre perdrait les sous-titres alignés à gauche et les lignes que le moteur
coupe en deux morceaux. Il est écarté aussi.

## Bandes des sous-titres (retenu)

Une vidéo place ses sous-titres aux mêmes hauteurs et en affiche des dizaines ;
un document filmé s'étale sur plusieurs lignes qui ne changent pas. Après le
filtre du décor fixe, on compte par bande de 5 % de la hauteur les textes
différents qui contiennent au moins une lettre. Les bandes qui en ont au moins
20 % de la plus riche sont gardées avec leurs voisines, et le reste est écarté.
Si la bande la plus riche a moins de 8 textes (extrait court, long carton), rien
n'est écarté.

Une première version comptait les apparitions d'une image à l'autre, à 30 %. La
relecture a montré qu'elle pouvait vider le relevé. Un chrono ou un compteur qui
change à chaque image, ou une ligne de document qui tremble entre deux bandes,
« apparaît » à chaque image et passe devant les sous-titres. Sur un extrait de
5 s, un seul sous-titre tombait aussi sous le seuil. Compter les textes
différents corrige les deux cas : un texte qui tremble ne compte qu'une fois, et
un chrono, sans lettre, ne compte pas. Les cas de la relecture sont des tests de
tests/test_subtitles.py : chrono, ligne qui tremble, second locuteur à 25 %,
extrait court.

Rejoué sur les lectures gardées (zone `bas`), mêmes 15 moments :

| Part de la bande la plus riche | XR-QCIZaJtc | pBJS4PscRLA | zJzr3WJrtkE |
|---|---|---|---|
| sans bandes | 1/15 | 10/15 | 13/15 |
| 15 % | 1/15 | 10/15 | 13/15 |
| 17 % | 2/15 | 10/15 | 13/15 |
| 18 % | 9/15 | 10/15 | 13/15 |
| 20 % (retenu) | 9/15 | 10/15 | 13/15 |
| 30 % | 9/15 | 10/15 | 13/15 |

Au-dessus de 21 %, un scénario de sous-titres placés à six hauteurs inégales
perd ses hauteurs rares. Le seuil est pris bas : s'il manque sa cible, le relevé
garde plus de décor, il ne perd pas de sous-titres.

Lecture réelle sur la carte graphique (exact, puis attendu contenu dans la lecture) :

| Zone | XR-QCIZaJtc | pBJS4PscRLA | zJzr3WJrtkE |
|---|---|---|---|
| image entière (défaut) | 0/15, 8/15 | 10/15, 11/15 | 13/15, 13/15 |
| bas | 9/15, 10/15 | - | - |

Sur l'image entière, les documents filmés de XR-QCIZaJtc couvrent toutes les
hauteurs, y compris celle des sous-titres : la zone `bas` reste le bon réglage
pour ce type de vidéo, et la compétence `lexia` le dit aux agents. Le texte qui
défile (générique, conversation filmée) traverse toutes les bandes : rien n'est
écarté, sans perte ni gain. La couleur n'est pas utilisée : les images sont lues
en niveaux de gris.

## Zone conseillée sur l'image entière

Sur l'image entière, les documents filmés de XR-QCIZaJtc gardent 15 à 24 % des
textes de la bande des sous-titres. Un second locuteur légitime en a 25 %, et
des sous-titres placés à des hauteurs rares 20 % : aucun seuil ne sépare ces cas
sans perdre de sous-titres. D'autres essais ne séparent pas mieux : regrouper les
lectures voisines (les sous-titres mot à mot se regroupent aussi), ou ne compter
que les textes lus pareils sur 2, 3, 5 ou 8 images de suite (0 à 5/15 selon la
longueur, sans tendance).

La lecture de l'image entière se limite donc à la zone des sous-titres quand le
décor en déborde nettement, et garde le relevé complet à côté. La zone est
centrée sur la bande la plus riche. Elle n'est appliquée que si le texte gardé
hors d'elle a moins de la moitié des textes de cette bande : « Finances » a deux
bandes de sous-titres aussi riches, et une zone couperait la seconde. Le relevé
de la zone est refiltré à partir des images déjà lues : ses bandes sont
recalculées à l'échelle de la zone, sans seconde lecture. Couper simplement le
relevé de l'image entière ne donnait que 2/15.

| Vidéo | Zone appliquée | Relevé rendu (exact, contenu) |
|---|---|---|
| XR-QCIZaJtc | bas | 8/15, 9/15 (image entière : 0/15, 8/15 ; lecture de la zone seule : 9/15) |
| pBJS4PscRLA | aucune | 10/15 |
| zJzr3WJrtkE | aucune | 13/15 |

## Détection des images qui changent (essayée, écartée)

Sur les moments que XR-QCIZaJtc lit encore de travers sur l'image entière, le
moteur n'est parfois pas appelé : le sous-titre change, mais l'écart moyen entre
les empreintes des deux images reste sous 4, car quelques mots pèsent peu sur
toute l'image. À 93,7 s, l'image est même identique depuis 93,1 s : c'est la
référence qui est décalée, pas la lecture.

Essai : déclarer aussi un changement quand le 99e centile des écarts par bloc
dépasse un seuil. Lecture réelle sur l'image entière (exact / contenu) :

| Critère | XR-QCIZaJtc | pBJS4PscRLA | zJzr3WJrtkE | Appels au moteur (XR) |
|---|---|---|---|---|
| écart moyen > 4 (retenu) | 8/9 | 10/11 | 13/13 | 399 |
| ou 99e centile > 60 | 9/10 | 10/11 | 13/13 | 476 |
| ou 99e centile > 40 | 6/9 | 10/10 | 13/13 | 604 |

Le seuil à 60 gagne un moment, celui à 40 en perd deux : pas de tendance, et un
coût de 20 à 50 % d'appels en plus. La détection reste telle quelle.
