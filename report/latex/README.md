# RecycleVision — Rapport académique intégral (LaTeX standard)

**Nouvelle édition de fond : 8 chapitres cohérents**, 4 annexes, bibliographie et figures originales. Le texte intégral (titres, corps, tableaux, légendes, pagination et couverture) utilise la police **Latin Modern Roman**, la variante serif classique de LaTeX. Aucun fichier de police externe n'est nécessaire. Compilation avec **pdfLaTeX + Biber**.

## Fichiers

- `main.tex` — unique point d'entrée et préambule partagé ; toutes les parties y sont incluses dans l'ordre.
- `cover.tex` — page de garde institutionnelle avec quatre auteurs et Pr. ABOUTABIT.
- `preliminaries.tex` — remerciements, résumé français, abstract anglais, glossaire et conventions.
- `chapters/01_...` à `chapters/08_...` — les huit grandes parties du travail.
- `chapters/A_gallery.tex` à `D_roadmap.tex` — atlas d'images, protocoles, métriques et feuille de route.
- `figures/` — figures du projet et graphiques des expériences, avec leurs références LaTeX.
- `references.bib` — bibliographie unique utilisée avec Biber.
- `evidence/` — résumés JSON/CSV qui documentent les résultats chiffrés.
- `build.sh` — compilation reproductible sur Linux/macOS (pdflatex/biber).

## Compilation

```bash
bash build.sh
```

Sortie : `outputs/RecycleVision_Rapport_Serif.pdf`.

Ou dans Overleaf : uploader tout le dossier, déclarer `main.tex` comme document principal, utiliser **pdfLaTeX** avec Biber.

## Structure des huit chapitres

1. Cadre de recherche et fondements de la segmentation.
2. Modèles et protocoles de comparaison.
3. PackWISE et architecture logicielle.
4. Segmentation zero-shot et validité statistique.
5. Robustesse des boîtes et adaptation du décodeur SAM.
6. Segmentation automatique, YOLO et chaîne hybride.
7. Analyse qualitative et perspectives industrielles.
8. Reproductibilité, limites et conclusions.

## Sources, portée et limites

Les résultats numériques de la version antérieure sont repris sans les modifier. Les principales comparaisons guidées utilisent des boîtes **oracle**, tandis que YOLO et l'hybride sont évalués en mode **automatique** avec des métriques différentes. Les mesures automatiques sur test sont **post-hoc**. Le rapport ne prétend pas mesurer une généralisation inter-site ni un déploiement certifié.

Les logos proviennent de la capture institutionnelle fournie et demeurent visuellement limités en résolution. Les fichiers originaux haute résolution, s'ils sont obtenus officiellement, peuvent simplement remplacer `figures/ensa_khouribga.png` et `figures/ums6.png`.


## Mise à jour ciblée à partir de `res.zip`

Cette révision conserve les 8 chapitres et les résultats déjà publiés. Elle ajoute seulement :

- Un exemple réel SAM / GrabCut avec masque COCO et IoU (chapitre 4) ;
- Deux planches de perturbations box-guided avec recalcul de l’IoU (chapitre 5) ;
- Les courbes mesurées de formation YOLO (40 époques, chapitre 6).

Ces ajouts exploitent les images et journaux déjà calculés. Aucun modèle n’a été réentraîné et aucune nouvelle précision n’est annoncée. Les grands checkpoints (`.pt`, `.pth`) sont volontairement exclus du projet LaTeX.
