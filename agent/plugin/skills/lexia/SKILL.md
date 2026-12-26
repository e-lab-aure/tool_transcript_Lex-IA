---
name: lexia
description: Transcrire un audio ou une vidéo, télécharger une vidéo, ou lire le texte incrusté dans une vidéo (sous-titres de TikTok, Reels, Shorts) avec LEX-IA sur ce PC. À utiliser dès qu'il faut le texte d'une vidéo, ce qui s'y dit ou ce qui s'y lit, une transcription, des sous-titres, ou garder une vidéo en local.
---

# LEX-IA

LEX-IA tourne sur ce PC (carte graphique) et répond sur `http://127.0.0.1:5000`.
Les outils `lexia` lui parlent et écrivent chaque résultat dans un dossier de
sortie durable (`LEXIA_OUTPUT_DIR`, par défaut `%USERPROFILE%\LEX-IA-sorties`) ;
chaque réponse donne ce dossier et la liste des fichiers.

## Quel outil

| Besoin | Outil |
|---|---|
| Ce qui se **dit** (audio d'un lien ou d'un fichier local) | `transcrire` |
| Ce qui se **lit** à l'écran (sous-titres incrustés) | `lire_sous_titres` |
| Garder la vidéo sur ce PC | `telecharger_video` |
| Une tâche rendue avec un état autre que `done` | `suivre` |

## Lire le texte d'une vidéo

1. Si la vidéo resservira (plusieurs lectures, autre zone), appelez d'abord
   `telecharger_video`, puis `lire_sous_titres` avec l'identifiant `tache` rendu :
   la vidéo n'est pas retéléchargée. Sinon, passez le lien directement.
2. `lire_sous_titres` lit l'image entière par défaut. Si le relevé contient du
   texte de décor (documents filmés, chiffres, noms, panneaux), relancez avec la
   zone où sont les sous-titres : `bas` (moitié basse, le cas le plus courant),
   `milieu` ou `haut`. Sur une vidéo qui filme des documents, la zone `bas`
   donne un relevé nettement plus propre que l'image entière. Une zone écarte
   aussi un sous-titre placé ailleurs : comparez avec le relevé de l'image
   entière avant d'en garder un seul.
   Si le relevé est vide ou paraît incomplet alors que la vidéo a des
   sous-titres, relancez de même avec la zone des sous-titres, puis recoupez
   avec `transcrire`.
3. Si l'audio compte aussi, appelez `transcrire` sur la même source et recoupez :
   un sous-titre incrusté reprend souvent la parole, et chacun corrige les
   erreurs de l'autre.

Le relevé (`texte`) recolle en phrases les morceaux de deux ou trois mots, chaque
ligne précédée de son heure `MM:SS` ; `sous-titres.srt` garde les morceaux avec
leurs temps exacts.

## Attente

Chaque outil attend jusqu'à 5 minutes. Au-delà, il rend `tache` et un état en
cours : appelez `suivre` avec cette `tache`, autant de fois que nécessaire.

## Limites

- Ce PC seulement, et LEX-IA doit tourner : sinon l'outil répond
  « LEX-IA ne répond pas ... lancez tray.bat ». Demandez alors à l'utilisateur
  de le lancer.
- LEX-IA garde ses résultats 24 h : au-delà, `suivre` répond « Tâche
  introuvable ou expirée ». Les fichiers du dossier de sortie restent.
- La lecture vise les sous-titres de réseaux sociaux en français et en anglais.
  Le texte qui reste au même endroit presque toute la vidéo (tee-shirt, logo) est
  écarté, et seules les bandes riches en textes différents (celles des
  sous-titres) sont gardées ; le décor qui croise ces bandes peut rester dans le
  relevé. Une ligne de sous-titre très rare (moins d'un texte sur cinq de la
  bande la plus riche) peut être écartée avec le décor.
- Une erreur sur un extrait donne la durée de la vidéo : corrigez `debut` ou
  `fin` d'après elle.
- Fichier local à transcrire : 512 Mio au plus ; au-delà, passez par un lien.
