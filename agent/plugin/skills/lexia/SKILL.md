---
name: lexia
description: Transcrire un audio ou une vidéo, télécharger une vidéo ou seulement son son (podcast filmé, discussion), lire le texte incrusté dans une vidéo (sous-titres de TikTok, Reels, Shorts), ou croiser ce qui s'affiche et ce qui se dit pour en faire la synthèse, avec LEX-IA sur ce PC. À utiliser dès qu'il faut le texte d'une vidéo, ce qui s'y dit ou ce qui s'y lit, une transcription, des sous-titres, un résumé fiable d'une vidéo, ou garder une vidéo en local.
---

# LEX-IA

LEX-IA tourne sur ce PC (carte graphique) et répond sur `http://127.0.0.1:5000`.
Les outils `lexia` lui parlent et écrivent chaque résultat dans un dossier de
sortie durable (`LEXIA_OUTPUT_DIR`, par défaut `%USERPROFILE%\LEX-IA-sorties`) ;
chaque réponse donne ce dossier et la liste des fichiers.

## Quel outil

| Besoin | Outil |
|---|---|
| Ce qui se **dit** (audio d'un lien, d'un téléchargement ou d'un fichier local) | `transcrire` |
| Ce qui se **lit** à l'écran (sous-titres incrustés) | `lire_sous_titres` |
| Garder la vidéo sur ce PC | `telecharger_video` |
| Garder seulement le son, ou une vidéo légère | `telecharger_video` avec `qualite="audio"` ou `"240"` |
| Aligner l'écran et la voix d'une même vidéo | `comparer` |
| Une tâche rendue avec un état autre que `done` | `suivre` |

## Télécharger, puis proposer la transcription

- Quand seul le son compte (podcast filmé, entretien, discussion), prenez
  `qualite="audio"`. Si l'utilisateur veut garder une image sans le poids,
  prenez `"240"` : environ sept fois moins lourd qu'en 1080p.
- Après chaque téléchargement, proposez la transcription, en texte ou en
  sous-titres (`transcription.txt` et `.srt` sont écrits ensemble), sauf si elle
  est déjà demandée : dans ce cas, enchaînez sans poser la question.
- Pour transcrire, passez la `tache` du téléchargement à `transcrire` : rien
  n'est retéléchargé. Pour une discussion, `voix=true` sépare les personnes.
- Un téléchargement en son seul n'a pas de sous-titres incrustés à lire.

## Analyser une vidéo : écran, voix et synthèse

Quand on demande ce que dit et montre une vidéo, ou un résumé fiable :

1. `telecharger_video` avec le lien : il rend `tache` et le chemin `video`.
2. `lire_sous_titres` avec cette `tache`. Si le résultat donne
   `zone_appliquee`, le relevé est déjà limité à la zone des sous-titres ; celui
   de l'image entière est dans `releve-image-entiere.txt`, à lire si un
   sous-titre semble manquer.
3. `transcrire` avec la même `tache` (la vidéo n'est pas retéléchargée ; passé
   24 h, donnez le chemin `video`), `langue` si vous la connaissez.
4. `comparer` avec la `tache` des sous-titres retenus et celle de la
   transcription : pour chaque phrase dite, les sous-titres affichés au même
   moment, puis le texte affiché sans parole (titres, chiffres, documents).
5. Synthèse, à partir de la comparaison :
   - ce qui est dit et ce qui est écrit concordent le plus souvent : la voix
     donne la phrase complète, l'écran l'orthographe des noms, des chiffres et
     des références (articles de loi, montants, dates) ;
   - corrigez chaque source par l'autre : l'écran colle des mots
     (« boutiquebien ») et confond des lettres, la voix déforme les noms
     propres et les chiffres ;
   - signalez ce qui n'apparaît que d'un côté (texte affiché sans parole, parole
     sans sous-titre) et toute contradiction, avec son heure `MM:SS` ;
   - dites ce que vous n'avez pas pu vérifier (texte de décor douteux, passage
     illisible).

## Lire le texte d'une vidéo

1. Si la vidéo resservira (plusieurs lectures, autre zone), appelez d'abord
   `telecharger_video`, puis `lire_sous_titres` avec l'identifiant `tache` rendu :
   la vidéo n'est pas retéléchargée. Sinon, passez le lien directement.
2. `lire_sous_titres` lit l'image entière par défaut. Si le relevé contient du
   texte de décor (documents filmés, chiffres, noms, panneaux), relancez avec la
   zone où sont les sous-titres : `bas` (moitié basse, le cas le plus courant),
   `milieu` ou `haut`. Quand du texte, souvent un document filmé, déborde
   nettement de la bande des sous-titres, la lecture de l'image entière se
   limite d'elle-même à leur zone (`zone_appliquee`) et garde le relevé complet
   dans `releve-image-entiere.txt`. Une zone écarte aussi un sous-titre placé
   ailleurs : comparez avec le relevé de l'image entière avant d'en garder un
   seul.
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
- « Le site bloque pour l'instant les téléchargements » : n'insistez pas, chaque
  nouvel essai peut prolonger le blocage. Proposez de réessayer plus tard, ou de
  transcrire un fichier déjà présent sur ce PC.
- Fichier local à transcrire : 512 Mio au plus ; au-delà, passez par un lien ou
  par la `tache` du téléchargement.
