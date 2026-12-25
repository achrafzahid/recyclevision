---
title: "RecycleVision : étude expérimentale de la segmentation universelle zero-shot avec SAM"
subtitle: "Comparaison à GrabCut, analyse de robustesse et extensions par apprentissage supervisé"
author: "[Nom(s) des étudiant(e)s — à compléter]"
date: "Décembre 2026"
lang: fr-FR
---

# Résumé

Ce travail étudie l'applicabilité du *Segment Anything Model* (SAM ViT-B) à la segmentation d'objets de déchets d'emballage photographiés sur des convoyeurs industriels. L'objectif principal est d'évaluer une méthode de segmentation **zero-shot**, sans réentraînement, par rapport à une méthode classique, **GrabCut**. Le protocole principal fournit aux deux méthodes la **même boîte englobante issue de l'annotation de référence**, puis mesure la qualité des masques au moyen de l'intersection sur union (IoU) et du score Dice. Nous étudions également la sensibilité de SAM à des boîtes perturbées. Des extensions distinctes explorent l'adaptation du décodeur de SAM, l'entraînement d'un modèle YOLO11n-seg et un système hybride YOLO → SAM.

Sur **241 objets de validation** provenant de **84 images éligibles**, SAM non réentraîné obtient une IoU moyenne de **0,9091**, contre **0,7466** pour GrabCut. Sur le jeu de test guidé, les scores sont de **0,9056** et **0,7458** pour **247 objets**. L'adaptation limitée au décodeur de SAM baisse la performance moyenne de validation à **0,8843**. En segmentation entièrement automatique sur la validation, l'entraînement d'un YOLO spécialisé fait progresser le score F1 à IoU 0,5 de **0,1061** (poids COCO non adaptés) à **0,7731** ; la combinaison YOLO → SAM atteint **0,7783**, avec un coût temporel nettement supérieur. Les conclusions sont limitées au domaine et aux protocoles évalués : la segmentation guidée n'est pas une détection automatique de déchets.

**Mots clés :** vision par ordinateur ; segmentation d'instances ; zero-shot ; SAM ; GrabCut ; YOLO ; emballages ; évaluation expérimentale.

# 1. Contexte et objectifs

La segmentation d'images consiste à associer à chaque pixel une appartenance à une région ou à un objet. Dans le secteur du tri des déchets, l'obtention de masques individuels constitue un élément de perception utile pour le suivi des objets, l'estimation de leur étendue visible ou l'assistance aux opérations de tri. Elle ne suffit pas, à elle seule, à identifier la nature du matériau ni à contrôler un robot.

Le **SAM** original est un modèle de fondation conçu pour fournir des masques d'objets à partir d'instructions spatiales, comme des points ou des boîtes. Son intérêt est de permettre une segmentation **sans réentraînement sur la tâche cible** [1]. À titre de référence classique, **GrabCut** réalise une extraction avant-plan/arrière-plan par graph cuts itératifs [2].

Nous formulons trois questions :

1. À indication d'objet identique, **SAM zero-shot** donne-t-il de meilleurs masques que GrabCut sur des images industrielles variées de déchets ?
2. Dans quelle mesure SAM dépend-il de la qualité géométrique de la boîte fournie ?
3. À titre d'extension, quel est l'effet de la spécialisation d'un modèle et quel compromis qualité/latence apparaît en détection et segmentation automatiques ?

Le **cœur de l'étude**, conforme à la consigne universitaire, est l'expérience non réentraînée SAM vs GrabCut et l'étude des limites. La formation des modèles SAM adaptés et YOLO appartient à une **extension séparée**.

# 2. Données et environnement

## 2.1. Jeu de données PackWISE v2

Nous utilisons **PackWISE v2**, publié via le dépôt de données Fraunhofer [3]. Le jeu comprend **586 images** de déchets d'emballages en environnement industriel, avec annotations au format COCO (masques d'instances, boîtes et catégories). Les dossiers de l'expérience contiennent **410 images d'entraînement**, **88 images de validation** et **88 images de test**, avec **23 catégories annotées** dans le jeu original.

Le système de segmentation guidée traite jusqu'à **trois objets éligibles par image**, après redimensionnement au plus grand côté **1024 px** et filtrage par aire minimale **64 px² dans l'image traitée**. De ce fait, les scores guidés portent sur un **sous-ensemble sélectionné** des annotations : 241 instances sur 84 images en validation et 247 instances sur 84 images en test. **Ils ne décrivent pas exhaustivement toutes les annotations du jeu**.

Le modèle YOLO automatique est entraîné sur une classe unique **« waste »** après conversion des annotations COCO au format segmentation YOLO. Les 88 images de validation automatique contiennent **990 objets annotés**.

## 2.2. Environnement logiciel et matériel

- **GPU :** NVIDIA GeForce RTX 4060 Laptop GPU, environ 8 Go de mémoire vidéo.
- **Modèle SAM :** SAM ViT-B, poids officiels `sam_vit_b_01ec64.pth` ; inférence CUDA.
- **Référence classique :** OpenCV GrabCut, CPU.
- **Modèle automatique :** YOLO11n-seg, 640 px, 40 époques pour la spécialisation PackWISE.
- **Logiciels :** Python, PyTorch, OpenCV, `pycocotools`, Ultralytics, NumPy et Pandas. *Les versions précises sont à figer dans le manifeste de publication.*

# 3. Méthodologie

## 3.1. Expérience principale : segmentation guidée sans réentraînement

Pour chaque instance retenue, le masque de référence et sa boîte sont décodés à partir du format COCO. La **même boîte de référence** est transmise à SAM et à GrabCut, puis les deux masques sont comparés à l'annotation correspondante. Les poids de SAM restent inchangés : le terme *zero-shot* signifie ici **absence de spécialisation sur PackWISE**, et **non absence d'une indication spatiale de l'objet**.

La mesure principale est :

$$
\mathrm{IoU}(P,G)=\frac{|P\cap G|}{|P\cup G|}
$$

Le score Dice est calculé par :

$$
\mathrm{Dice}(P,G)=\frac{2|P\cap G|}{|P|+|G|}
$$

Les scores sont moyennés sur les objets évalués. Une comparaison appariée utilise les identifiants image/annotation identiques pour chaque méthode. Le temps de **décodage du masque SAM**, après extraction des caractéristiques de l'image, est distingué du coût complet d'encodage de l'image.

## 3.2. Étude de robustesse des boîtes

Nous appliquons à la boîte de référence des perturbations de **5, 10 et 20 %** de ses dimensions, selon trois modes : agrandissement, réduction et translation. Chaque côté est modifié du pourcentage indiqué ; par exemple, la réduction de 20 % *de chaque côté* laisse 60 % de la largeur et de la hauteur initiales. Pour les translations, les directions sont reproductibles à l'aide d'une graine fixe. Toutes les coordonnées sont bornées à la taille de l'image.

Ce protocole comprend **241 objets**, **84 images**, **2 410 inférences de masques** et une graine aléatoire fixée à **42**. Il vise à caractériser la sensibilité aux erreurs de localisation en entrée, mais ne remplace pas l'étude d'un détecteur réel.

## 3.3. Extensions avec apprentissage

**SAM adapté :** seuls les paramètres du décodeur de masques sont optimisés, tandis que les encodeurs d'images et de prompts restent gelés. Environ **1 120 masques d'entraînement éligibles** et **241 masques de validation** sont utilisés par époque ; le meilleur checkpoint est sélectionné sur la validation, jamais sur le test.

**YOLO :** un modèle de segmentation d'instances YOLO11n est spécialisé sur PackWISE pour une catégorie unique, `waste`. Il fonctionne **sans boîte manuelle** et prédit lui-même les régions candidates. Les annotations converties en polygones YOLO ne conservent, dans notre convertisseur initial, que le plus grand contour extérieur : les trous et les composantes disjointes peuvent être perdus.

**Hybride YOLO → SAM :** YOLO fournit les boîtes, puis SAM génère de nouveaux masques à partir des **mêmes propositions**. L'évaluation automatique utilise un appariement un-à-un au seuil **IoU masque ≥ 0,5** et présente TP, FP, FN, précision, rappel et F1. **Ce F1 n'est ni la mAP COCO, ni l'IoU moyenne guidée**.

# 4. Résultats

## 4.1. Comparaison classique vs zero-shot

| Jeu / méthode | Instances retenues | IoU moyenne | Dice moyen |
| --- | ---: | ---: | ---: |
| Validation — GrabCut | 241 | 0,7466 | 0,814 (environ) |
| Validation — SAM ViT-B zero-shot | 241 | **0,9091** | 0,943 (environ) |
| Test — GrabCut | 247 | 0,7458 | 0,8135 |
| Test — SAM ViT-B zero-shot | 247 | **0,9056** | 0,9442 |

L'avantage moyen apparié de SAM sur la validation est **+0,1625 IoU**, avec intervalle bootstrap à 95 % regroupé par image **[+0,1278 ; +0,1970]**. SAM obtient un meilleur score sur **217/241** objets de validation. Les résultats guidés sur le test sont proches de ceux de validation, ce qui renforce la cohérence interne de ce protocole.

![IoU guidée sur le jeu de test. SAM et GrabCut utilisent les mêmes boîtes issues des annotations.](../figures/test_guided_iou.png){ width=14cm }

*Figure 1 — Comparaison de l'IoU moyenne, sur 247 instances du jeu de test PackWISE ; valeurs mesurées.*

## 4.2. Robustesse des prompts

| Modification de la boîte (20 %) | IoU moyenne SAM | Baisse vs référence |
| --- | ---: | ---: |
| Référence intacte | **0,9091** | — |
| Agrandissement | 0,8494 | −0,0597 |
| Translation | 0,5579 | −0,3512 |
| Réduction | 0,3407 | −0,5684 |

Le système est relativement résistant aux boîtes trop larges, mais nettement moins à une localisation inexacte ou à une boîte qui exclut une partie du sujet. **198/241** masques tombent sous IoU 0,5 lors de la réduction de 20 %. Cette condition est sévère : la boîte conserve alors seulement **36 % de sa surface d'origine** si elle n'est pas tronquée par les limites d'image.

![Évolution de l'IoU de SAM lors des perturbations des boîtes.](../figures/prompt_robustness.png){ width=14cm }

*Figure 2 — Sensibilité de SAM ViT-B à l'agrandissement, à la réduction et à la translation des boîtes.*

## 4.3. Effet du fine-tuning de SAM

| Méthode guidée (validation) | IoU moyenne |
| --- | ---: |
| GrabCut | 0,7466 |
| SAM initial | **0,9091** |
| SAM avec décodeur adapté | 0,8843 |

L'adaptation du décodeur conduit à une baisse de **2,48 points de pourcentage d'IoU**. Le modèle initial gagne sur **202/241** objets ; le modèle adapté gagne sur **39/241**. La perte d'entraînement diminue pendant les trois époques, mais la qualité sur validation passe de **0,8843** à **0,8830** puis **0,8774**. Le meilleur checkpoint utilisé est celui de la première époque.

![Effet de l'adaptation du décodeur SAM sur le benchmark guidé.](../figures/guided_models_validation.png){ width=14cm }

*Figure 3 — Comparaison guidée à boîtes de référence identiques (validation).* 

Ce résultat n'implique pas que le fine-tuning soit inutile en général ; il décrit **ce réglage précis**, avec une quantité de données limitée et le seul décodeur optimisé. Des masques difficiles ont bénéficié individuellement de l'adaptation, mais l'effet global est défavorable.

## 4.4. Détection et segmentation automatiques

| Modèle automatique (validation) | F1 à IoU 0,5 | Rappel | Temps médian mesuré / image |
| --- | ---: | ---: | ---: |
| YOLO11n-seg COCO initial, non adapté | 0,1061 | 0,0566 | 8,11 ms |
| YOLO11n-seg spécialisé PackWISE | 0,7731 | 0,7556 | 9,03 ms |
| YOLO spécialisé + SAM original | **0,7783** | 0,7606 | 481,35 ms |

La spécialisation YOLO améliore fortement la découverte des objets. Le réseau initial ne couvre pas naturellement la catégorie générique `waste` : la comparaison représente donc l'effet d'une **adaptation de tâche complète** plutôt qu'une comparaison contrôlée des seules frontières de masques. L'hybride accroît légèrement le F1 (**+0,0052**) mais multiplie le temps médian mesuré d'environ **53**. Les résolutions internes diffèrent : YOLO utilise **640 px**, et SAM est appliqué sur des images pouvant atteindre **1024 px** sur leur plus grand côté.

![F1 des modèles en segmentation automatique sur validation.](../figures/auto_models_validation.png){ width=14cm }

*Figure 4 — Ce F1 est basé sur l'appariement de masques au seuil IoU 0,5 ; il n'est pas comparable directement à l'IoU guidée de la figure 3.*

![Exemple de prédictions YOLO sur des emballages, rapprochées de leurs annotations.](../figures/sample_gt_vs_yolo.png){ width=14cm }

*Figure 5 — Exemple qualitatif PackWISE : annotations d'instances à gauche, segmentation YOLO à droite. Les panneaux d'origine sont fournis par les sorties d'évaluation du projet ; les couleurs ne désignent pas des matériaux.*

# 5. Discussion et limites

**Privilège des boîtes de référence.** L'expérience principale attribue à chaque algorithme la boîte correcte issue de l'annotation. Elle mesure la **segmentation d'un objet indiqué**, non sa découverte automatique. Il serait incorrect de présenter 0,9091 IoU comme la performance d'un système de tri sans intervention.

**Importance des prompts.** La forte dégradation sous réduction/translation montre que la qualité des masques SAM dépend de la localisation en entrée ; une intégration industrielle a besoin d'un détecteur suffisamment fiable et de règles de gestion des échecs.

**Données et représentativité.** Les images PackWISE couvrent diverses formes et catégories d'emballages, mais un seul **domaine d'acquisition**. Les images issues de séquences de convoyeur peuvent être corrélées ; une analyse des groupes de prises de vue et une validation sur un autre site seraient nécessaires pour une conclusion de généralisation industrielle.

**Biais de sélection des objets.** Les objets très petits dans l'image redimensionnée sont filtrés et l'échantillonnage guidé se limite à trois objets par image. Les moyennes ne constituent pas une évaluation exhaustive de toutes les annotations.

**Limites des labels YOLO.** La conversion des masques COCO en polygones YOLO peut supprimer trous et composantes disjointes, ce qui modifie la cible supervisée. Un audit d'annotations s'impose avant de revendiquer des masques parfaits.

**Vitesse et déploiement.** La latence de décodage SAM seule (**environ 4,5 ms par boîte**) n'inclut pas l'encodage de l'image ; la comparaison de bout en bout est plus favorable au modèle YOLO spécialisé dans notre implémentation. Ces mesures ne suffisent pas à certifier un fonctionnement temps réel sur un convoyeur ni à évaluer la précision matérielle d'un tri réel.

**Portée des tests.** Le jeu de test a déjà été examiné pour l'expérience guidée. Les futurs tests des modèles automatiques sur PackWISE devront être décrits comme des analyses **post-hoc** plutôt que comme un nouvel ensemble totalement indépendant. Une vérification sur un domaine externe annoté renforcerait la validité externe.

# 6. Conclusion

Dans l'environnement PackWISE et avec des boîtes de référence identiques, **SAM ViT-B sans réentraînement** segmente les objets d'emballage plus précisément que **GrabCut**. Le résultat se reproduit sur les sous-ensembles de validation et de test sélectionnés. La robustesse n'est toutefois pas uniforme : des boîtes translatées ou trop serrées dégradent fortement les masques.

L'extension supervisée montre deux résultats complémentaires : (i) une adaptation simple du décodeur de SAM peut **réduire** l'IoU moyenne ; (ii) la spécialisation d'un détecteur/segmenteur YOLO permet une **détection automatique** nettement meilleure pour cette tâche. Ajouter SAM derrière YOLO améliore modestement les masques dans notre évaluation, mais entraîne un coût de calcul élevé.

**Recommandation technique :** conserver SAM zero-shot comme référence forte pour les masques **guidés** et YOLO spécialisé comme option pratique pour la **segmentation automatique**. L'hybride YOLO→SAM est une piste de recherche ciblée, non une solution universellement préférable. Pour une application industrielle réelle, il faut encore valider la généralisation, le débit et les échecs sur d'autres installations.

# 7. Travaux à compléter avant remise

- [ ] Insérer noms, établissement, filière, enseignant et date de remise.
- [ ] Ajouter **4 à 8 panneaux** de masques lisibles avec identifiants image/objet : SAM, GrabCut, vérité terrain et exemples de perturbations.
- [ ] Ajouter les **trois** évaluations automatiques sur PackWISE `test` si elles sont exécutées ; bien les marquer *post-hoc*.
- [ ] Vérifier dans les journaux le nombre d'images/objets et les paramètres exacts de tous les tableaux.
- [ ] Décrire, si réalisé, un petit test de généralisation sur un autre jeu annoté d'images de déchets (par exemple TACO) **sans réentraînement** de SAM.
- [ ] Capturer une preuve de fonctionnement de l'application et inclure le lien vers le dépôt GitHub.

# Références

[1] Kirillov, A. et al. (2023), **Segment Anything**, ICCV. https://arxiv.org/abs/2304.02643

[2] Rother, C., Kolmogorov, V., Blake, A. (2004), **GrabCut — Interactive Foreground Extraction using Iterated Graph Cuts**, ACM Transactions on Graphics (SIGGRAPH). https://www.microsoft.com/en-us/research/publication/grabcut-interactive-foreground-extraction-using-iterated-graph-cuts/

[3] Fraunhofer, **PackWISE: Packaging Waste Instance Segmentation Dataset for Model Training and Evaluation**, version 2, COCO annotations, licence CC BY 4.0. https://fordatis.fraunhofer.de/handle/fordatis/463.2?locale=en

[4] Ultralytics, **Instance Segmentation Documentation**, modèle YOLO11n-seg et métriques de segmentation. https://docs.ultralytics.com/tasks/segment/

---

**Note scientifique :** ce rapport est un **brouillon basé sur les métriques effectivement communiquées**. Il doit être relu, les figures finales vérifiées et les éléments manquants complétés avant une remise officielle. Il n'est pas une attestation d'un système de tri industriel prêt à déployer.
