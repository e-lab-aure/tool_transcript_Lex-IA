# LEX-IA

LEX-IA transcrit des enregistrements et des vidéos YouTube sur un ordinateur équipé d’un GPU NVIDIA.

## Premiers pas

1. Lance `tray.bat`. Quand l’icône près de l’horloge devient verte, double-clique dessus pour ouvrir LEX-IA.
2. Colle un lien YouTube ou dépose un fichier dans la même zone, puis clique sur **Transcrire**. Avec un lien, tu peux aussi télécharger la vidéo, une version légère (240p) ou le **son seul**, utile pour un podcast filmé ou une discussion. Coche **Transcrire en même temps** pour enchaîner avec la transcription, ou clique sur **Transcrire** une fois le fichier prêt : rien n'est retéléchargé, et le résultat s'exporte en texte ou en sous-titres.
   Pour un podcast de 1 h 07, compte environ 700 Mo en 1080p, 100 Mo en 240p et 65 Mo pour le son seul.
3. Une fois la transcription prête, choisis **Relire et corriger** pour modifier le texte en écoutant l’audio. Tu peux aussi exporter directement depuis le résultat.

Pour un entretien dont tu connais les participants, coche **Distinguer les personnes qui parlent** et indique le **Nombre exact**. Pour une vidéo où tu connais seulement la limite, utilise **Nombre maximal**. Sinon, garde **Autodétection**.

Pour un extrait, ouvre **Choisir un extrait** près de la source. Saisis par
exemple `12:30` pour commencer à 12 minutes 30 secondes. Laisse la fin vide pour
aller jusqu’à la fin du média. Les repères du lecteur et des sous-titres sont
comptés depuis le début de l’extrait. Le JSON conserve aussi sa position dans la source.
Clique sur **Revenir au média entier** pour enlever les repères.

## Prérequis
- Windows x64 et Python 3.12 avec le lanceur `py.exe`
- GPU NVIDIA avec pilote compatible CUDA 12.8, bibliothèques CUDA 12 et cuDNN 9 accessibles à CTranslate2
- ffmpeg dans le PATH
- Git (pour l'installation de transformers depuis son dépôt)

## Installation

Depuis l'explorateur ou une invite de commandes Windows :

```bat
install.bat
```

Le script réutilise ou crée `.venv`, installe les versions de [constraints-windows.txt](constraints-windows.txt)
et vérifie CUDA. Pour repartir de zéro, arrête LEX-IA, renomme `.venv` en `.venv.old`,
puis relance le script. Les modèles sont téléchargés à leur première utilisation.

Pour activer la diarisation, copie `.env.example` en `.env`, accepte les conditions
de [Community-1](https://huggingface.co/pyannote/speaker-diarization-community-1) et
renseigne `HF_TOKEN`. Dans les **Réglages avancés**, **Vérifier la détection des voix** vérifie le chargement du modèle local.
Un jeton précédemment utilisé pour pyannote 3.1 peut être réutilisé s'il a accès à Community-1.

## Lancement

### Icône de zone de notification (recommandé)
```bat
tray.bat
```
Une icône apparaît près de l'horloge et pilote le serveur sans console.

Menu (clic droit) :
- **Ouvrir LEX-IA** ouvre http://localhost:5000, comme le double-clic sur l’icône.
- **Démarrer le serveur**, **Suspendre**, **Reprendre**, **Redémarrer le serveur** et **Arrêter le serveur** pilotent le serveur.
- **Ouvrir le journal** — sortie du serveur dans `logs/server.log`
- **Afficher l’icône au démarrage de Windows** crée le raccourci de démarrage de session.
- **Démarrer le serveur avec l’icône** lance le serveur à l’ouverture de l’icône.

Couleur de l'icône : gris = arrêté, bleu = démarrage, vert = prêt, orange = suspendu, rouge = erreur.

Le serveur devient prêt après le chargement de Cohere Transcribe 2. pyannote se charge
à sa première utilisation. **Suspendre** gèle le processus mais garde la VRAM allouée ; seul
**Arrêter le serveur** décharge les modèles du GPU.

### Console
```bat
run.bat
```

## Démarrage automatique de Windows

Coche **Afficher l’icône au démarrage de Windows** dans le menu de l’icône. Un raccourci est créé
dans le dossier de démarrage de la session, sans droits administrateur. Décoche
pour le retirer.

## Mise à jour yt-dlp

Au démarrage, LEX-IA vérifie si une nouvelle version de yt-dlp est disponible.
La tentative dure au maximum une minute. Si elle échoue, le serveur continue à démarrer.
La version utilisée est visible sous **Mode d’emploi → Module YouTube**.

Pour lancer une mise à jour manuelle, arrête LEX-IA puis lance le script suivant.
```bat
update.bat
```

Relance le serveur après `update.bat`. Pour conserver les versions verrouillées
par `install.bat`, définis `LEXIA_SKIP_YTDLP_UPDATE=1` dans `.env`.

## Architecture

![Architecture LEX-IA](docs/lex_ia_architecture.svg)


Cohere Transcribe 2 transcrit les 14 langues proposées en mode clean, sans les "euh" ni les répétitions, et horodate chaque mot. Les phrases faites seulement de "ouais", "oui", "hum" ou "d'accord" sont retirées du texte, sauf quand elles répondent à une question. pyannote Community-1 distingue les voix, yt-dlp et Deno récupèrent les sources, FFmpeg traite les médias, et Flask et Waitress servent l’application sur le réseau local.

## Corriger et exporter

Dans **Relire et corriger**, **Nommer ou fusionner les voix** affiche le temps de parole
et permet d’écouter un extrait avant de renommer ou de fusionner une voix. Pour
défaire une fusion, efface son choix dans cette fenêtre.

Ouvre **Ajuster la détection des voix** et choisis **Relancer la détection** pour
recalculer les attributions sur les passages existants. Le texte et les repères de
temps sont conservés. **Annuler la dernière correction des voix** rétablit les
anciennes attributions, les noms et les fusions, y compris après une relance.
Si la détection échoue, tu peux toujours relire et exporter le texte.

Dans **Vérifier les voix**, clique sur **Comparer les voix**. L’application
sélectionne des extraits où une seule voix parle et les compare aux passages de
la transcription. Tu peux confirmer un extrait clair par voix pour aider la
comparaison. Écoute ensuite le passage et sa référence, puis applique ou écarte
la réattribution ou la fusion proposée. Les corrections gardent le texte et les
repères de temps. Les références de cette vérification restent propres à cet
enregistrement.

Quand plusieurs personnes parlent ensemble, **Paroles simultanées détectées**
permet de choisir et de réécouter un passage dans le lecteur. Le JSON conserve
les tours de toutes les voix détectées et les intervalles de chevauchement.
**Passage suivant à vérifier** parcourt ces moments, les attributions incertaines
signalées par la comparaison et les rapprochements ambigus avec une empreinte.
Tu peux marquer les passages écoutés.

### Reconnaître les voix qui reviennent

1. Dans **Relire et corriger → Nommer ou fusionner les voix**, écoute l’extrait,
   renseigne le nom puis clique sur **Enregistrer l’empreinte**. Choisis de
   préférence un passage où la personne parle seule. Un même nom peut recevoir
   jusqu’à trois références récentes, utiles si le micro change.
2. Pour un nouvel enregistrement, coche **Distinguer les personnes qui parlent**
   puis **Reconnaître les voix enregistrées dans ce navigateur** dans les
   réglages avancés. Tu peux aussi demander ces noms depuis le lecteur.
   Les voix ambiguës gardent leur numéro. Lors d’une relance sur le même média,
   LEX-IA reprend les noms dont l’attribution reste suffisamment stable.
3. Ouvre **Mes empreintes vocales** dans les réglages avancés pour les consulter,
   les renommer ou les supprimer. Seuls les vecteurs que tu enregistres sont
   conservés dans ton navigateur, pour l’adresse de LEX-IA que tu utilises.
   Les enregistrements audio ne font pas partie des empreintes.

### Envoyer une page d’écoute

Dans **Exporter**, **Page d’écoute avec l’audio (.html)** produit un seul fichier
HTML, audio inclus, à envoyer tel quel. La personne l’ouvre dans son navigateur,
sans connexion ni installation :

- un clic sur un mot ou sur un nom place l’audio à cet endroit ;
- pendant la lecture, le mot entendu est surligné et la page le suit ;
- **Corriger le texte** permet de modifier la transcription, et les corrections
  restent dans son navigateur ;
- elle peut télécharger l’audio, la transcription ou les deux en une archive.

La page reprend les corrections et les noms donnés aux voix dans LEX-IA. Comme
l’audio, elle peut être produite pendant 24 heures après la transcription.

### Garder des échantillons de voix

Dans **Nommer ou fusionner les voix**, **Télécharger ses échantillons de voix**
produit une archive ZIP de tous les passages où la personne parle seule, à la
qualité de l’enregistrement d’origine, chacun avec son texte. Le format LJSpeech
(`wavs/` et `metadata.csv`) convient à la plupart des outils de clonage de voix,
et `reference.wav` sert aux outils qui partent d’un seul extrait. Les voix
fusionnées sont réunies. Ces échantillons restent disponibles 24 heures après
la transcription : télécharge-les avant. À n’utiliser qu’avec l’accord des
personnes enregistrées.

Filtre les passages par locuteur pour écouter un extrait et change le locuteur
d'un passage directement près de son timestamp. Le menu **Exporter** reprend le
texte corrigé dans l'ensemble du lecteur, même si un filtre est actif.

- **TXT** pour le texte et **JSON** pour les passages horodatés, les locuteurs et les tours du modèle.
- **SRT** ou **VTT** pour les sous-titres : chaque passage est horodaté.

Le WAV nécessaire à la relance est conservé temporairement avec le résultat,
environ 110 Mio par heure d'audio. Les exports téléchargés restent sur ton ordinateur.

Pour comparer les réglages sur un entretien ou une vidéo, suis le
[protocole d'évaluation](docs/evaluation-diarisation.md).

Quatre transcriptions peuvent être admises à la fois et sont traitées dans l'ordre d'arrivée.
Deux téléchargements vidéo peuvent tourner en parallèle. Les résultats et leurs médias
expirent après 24 heures. **Reprendre le dernier traitement** le retrouve après
un rechargement tant qu’il est disponible. **Enregistrer le brouillon** conserve
le texte, les noms et les retouches dans ce navigateur. Le brouillon reste
exportable après l’expiration de l’audio sur le serveur.

Les tests locaux utilisent FFmpeg et ne téléchargent aucun modèle :

```bat
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Avec Node.js installé, `node tests/test_editor.cjs` vérifie le lecteur, les fusions et le suivi des jobs.

## Lire les sous-titres incrustés

`POST /read-subtitles` lit le texte dessiné dans l'image d'une vidéo, comme les
sous-titres des TikTok, Reels et Shorts, en français ou en anglais. Le moteur
PaddleOCR (PP-OCRv5 latin) tourne sur la carte graphique, dans la même file que
les transcriptions. Le résultat est un relevé horodaté, sans doublon : une phrase
qui apparaît mot à mot n'est gardée qu'une fois, entière, et les morceaux qui se
suivent sont recollés en phrases. Il se télécharge en SRT, TXT ou JSON (voir
[API.md](API.md)).

- **Zone** : l'image entière par défaut. `bas`, `milieu` ou `haut` écartent le
  texte du décor hors de cette partie de l'image ; les sous-titres de réseaux
  sociaux tombent le plus souvent dans la moitié basse.
- Le texte qui reste au même endroit presque toute la vidéo (tee-shirt, logo) est
  écarté. Seules les bandes horizontales riches en textes différents, celles des
  sous-titres, sont gardées : un document filmé, dont les lignes ne changent pas,
  en est en bonne partie écarté. Celui qui croise la bande des sous-titres reste :
  sur ces vidéos, la lecture de l'image entière se limite d'elle-même à la zone
  des sous-titres (`zone_applied`) et garde à côté le relevé de l'image entière.
  Un extrait trop court pour trancher n'est pas filtré.
- La mesure qui a fixé le moteur et ces règles est dans
  [docs/evaluation-ocr.md](docs/evaluation-ocr.md).

## Utiliser LEX-IA depuis un agent

Le serveur d'outils [agent/plugin/lexia_mcp.py](agent/plugin/lexia_mcp.py) donne
aux agents cinq outils : `transcrire`, `telecharger_video` (vidéo, vidéo
légère ou son seul), `lire_sous_titres`,
`comparer` (aligne dans le temps l'écran et la voix d'une même vidéo, pour en
faire la synthèse) et `suivre`. Il parle à LEX-IA sur ce PC seulement : LEX-IA doit tourner.

Prérequis : [uv](https://docs.astral.sh/uv/), qui installe le SDK MCP au premier
lancement, à part de `.venv`.

**Claude Code** : le dépôt est aussi une place de marché de plugins.

```text
/plugin marketplace add C:\chemin\vers\tool_LEX-IA
/plugin install lexia@lex-ia
```

Le plugin ajoute les outils et une compétence qui explique quand s'en servir.

**Codex** : dans `~/.codex/config.toml`. Le délai de 360 s dépasse les 5 minutes
qu'attend chaque outil avant de rendre la main à `suivre`.

```toml
[mcp_servers.lexia]
command = "uv"
args = ["run", "--quiet", "--script", "C:\\chemin\\vers\\tool_LEX-IA\\agent\\plugin\\lexia_mcp.py"]
tool_timeout_sec = 360
# Pour `codex exec`, qui ne peut pas demander d'approbation :
# default_tools_approval_mode = "approve"
```

Variables d'environnement facultatives :

- `LEXIA_URL` : adresse de LEX-IA, `http://127.0.0.1:5000` par défaut ;
- `LEXIA_OUTPUT_DIR` : dossier des résultats, `%USERPROFILE%\LEX-IA-sorties` par
  défaut. Chaque résultat y a son sous-dossier `AAAA-MM-JJ_HHMM_<titre>`, qui reste
  après les 24 heures de LEX-IA.
