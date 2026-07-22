# Drone RL Physics

Un quadrotor 3D léger, écrit avec NumPy et Pygame, entraîné par PPO à parcourir
en boucle quatre portes directionnelles. Le moteur utilise les unités SI et
sépare corps rigide, propulsion, parcours, contrôle, réseaux, rendu et training.

## Installation

```bash
python -m pip install -e ".[dev]"
```

Python 3.10 ou supérieur est supporté.

## Lecture du meilleur agent

```bash
python env.py
```

Le runner charge `saved_models/drone_race_best_v5.pt`, ou utilise
`drone_race_v5.pt` si aucun checkpoint best n'existe encore. La politique joue
en direct. `Tab` alterne à tout moment entre l'agent et le pilotage manuel,
`Espace` relance l'épisode et `Échap` ferme la fenêtre.

Pour reprendre le contrôle manuel des moteurs :

```bash
python env.py --manual
```

| Touches | Action |
|---|---|
| `1–4` | Augmenter individuellement les moteurs |
| `5–8` | Diminuer individuellement les moteurs |
| `H` | Régime de sustentation théorique |
| `0` | Couper les quatre moteurs |
| `Espace` | Réinitialiser le drone |
| `Z/S`, `Q/D`, `A/E` | Déplacer la caméra |
| Flèches | Tourner la caméra |

Les quatre actions moteur sont des consignes absolues dans `[0, 1]`. Un rotor
ne pousse que selon le haut local du drone. Les couples de réaction alternent
CW/CCW afin de rendre le lacet contrôlable.

L'Actor sort directement `[M1, M2, M3, M4]`. Il n'existe aucun mixer
`collective/pitch/roll/yaw` entre le réseau et la physique. PPO utilise une
gaussienne interne sur quatre logits, puis une sigmoïde transforme chacun d'eux
indépendamment en consigne moteur bornée.

## Entraînement

```bash
python train.py
```

Les constantes majeures du monde, de PPO et des sorties sont regroupées dans
`config.py`. L'entraînement est headless par défaut et écrit les checkpoints
dans `saved_models/` ainsi que les courbes dans `visualizations/`.
Pour voir l'apprentissage, utiliser `RENDER_TRAINING = True` ; la constante
`RENDER_EVERY_N_EPISODES` choisit l'intervalle (`1` = chaque épisode, `10` =
épisodes 1, 11, 21, etc.). Chaque step de l'épisode sélectionné est affiché et
le premier épisode est toujours sélectionné.
Pendant ces épisodes, `TRAIN_CAMERA_AUTO_TRACK = True` place automatiquement la
caméra au-dessus du drone et le garde centré. La hauteur et le recul sont réglés
par `TRAIN_CAMERA_HEIGHT` et `TRAIN_CAMERA_DISTANCE`; le runner libre conserve sa
caméra manuelle.

Pour initialiser actor et critic depuis des poids existants, régler
`LOAD_MODEL = True`. `LOAD_MODEL_PATH` choisit le checkpoint. Chaque lancement
repart malgré tout à l'épisode 1, avec un curriculum, des optimiseurs, des RNG et
des métriques neufs. Les checkpoints ne sauvegardent aucun état de progression.
La configuration PPO critique est embarquée et vérifiée. Les checkpoints `v4`
et antérieurs sont incompatibles avec les sorties moteurs directes `v5`.

`EVAL_ENABLED = False` désactive entièrement la baseline et les évaluations
périodiques. `EVAL_INTERVAL` et `EVAL_EPISODES` ne sont utilisés que lorsque
l'évaluation est activée.

Le reset place d'abord le drone avant la porte 1, puis randomise progressivement
le segment de départ, la position, l'inclinaison et les vitesses. Un professeur
de course vise un point au-delà de la porte et fournit le prétrain puis DAgger.
Pendant PPO, sa correction est calculée sur chaque état réellement visité par la
politique, jamais sur un dataset fixe caché. Le Critic apprend seul pendant les
`CRITIC_WARMUP_EPISODES` premiers épisodes afin de ne pas dégrader l'Actor déjà
compétent. Ensuite l'Actor utilise un learning rate plus conservateur que le
Critic, et la loss teacher online décroît progressivement jusqu'à zéro.

Une évaluation déterministe multi-seed de 60 secondes mesure portes valides par
minute, temps par segment, tours, erreurs et survie. Le débit de portes sélectionne
en priorité `drone_race_best_v5.pt`; `drone_race_v5.pt` reste le dernier modèle
sauvegardé. Les checkpoints contiennent uniquement les poids et métadonnées.

## Parcours

Les quatre anneaux verticaux forment un carré de 8 m à 2 m d'altitude. Ils doivent
être franchis dans l'ordre `1 → 2 → 3 → 4 → 1`, selon leur flèche. Un passage est
valide lorsque le centre traverse le plan dans le bon sens et que le corps ainsi
que les quatre centres de rotors tiennent dans le rayon de 1,25 m. Les anneaux ne
sont pas solides. Une traversée avant mal centrée ou hors ordre est pénalisée ;
une traversée en sens inverse termine immédiatement l'épisode.

## Vérification

```bash
python -m pytest
python -m pytest --cov
python -m pytest -m benchmark
python -m tests.benchmarks.run all --steps 600
python -m tests.benchmarks.train_learning
```

Les scénarios vérifient notamment la chute libre, la sustentation, les couples
de roulis/tangage/lacet, la collision au sol, la norme du quaternion et le débit
headless. Le débit est mesuré mais n'est volontairement pas comparé à un seuil
dépendant de la machine.

## Contrat de l'environnement

```python
observation = env.reset(seed=43)  # float32, shape (31,)
observation, reward, terminated, truncated, info = env.step(action)  # action: (4,)
```

L'observation est une chaîne relative exprimée dans le repère du drone : position
et normale de la porte courante, delta et normale vers la suivante, delta et
normale vers la porte d'après. Les distances sont divisées par 10. Elle contient
ensuite la vitesse locale divisée par la vitesse cible, la verticale du monde vue
depuis le drone, la vitesse angulaire locale divisée par 5 et les quatre poussées
réelles normalisées. Elle ne contient ni position, ni cap, ni numéro de porte
absolus.

Une traversée dans le sens inverse d'une porte termine immédiatement l'épisode
avec `done_reason="reverse_crossing"`. Elle compte comme traversée invalide : la
récompense reçoit donc la pénalité d'invalidité et la pénalité terminale.
