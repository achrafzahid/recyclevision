# RecycleVision — 8-slide academic presentation (French)

1. **Problème et consigne (45 s).** Segmentation universelle zero-shot ; comparaison SAM vs GrabCut ; livrable = masques, métriques et limites. Show one example conveyor image.
2. **Données et protocole (60 s).** PackWISE v2, 586 images / COCO masks; exact same **oracle bounding box** fed to GrabCut and SAM; 241 val, 247 test paired objects; differences from automatic detection.
3. **Méthodes (60 s).** Original SAM ViT-B without retraining, classical GrabCut, IoU and Dice; separate mask-image encoder timing note.
4. **Résultats principaux (60 s).** Validation SAM .9091 vs GrabCut .7466, held-out guided test .9056 vs .7458; image-cluster 95% CI val .1278–.1970; display test chart and one 4-panel actual comparison.
5. **Limites observées (70 s).** Robustness under 5–20% perturbations; expand/shift/shrink graph; show one shifted-mask failure with GT; 20% shrink → .3407 IoU mean, but emphasize severe geometric occlusion and object selection.
6. **Extension supervision (60 s).** SAM decoder adaptation worsened .9091 → .8843; YOLO unadapted F1 .1061 → trained .7731; explain why metrics differ.
7. **Production trade-off (60 s).** YOLO→SAM F1 .7783 vs .7731 YOLO, latencies 481.35 vs 9.03 ms/image in current implementation; picture of crowded detections. No claim of real-time certified sorting.
8. **Conclusion et suites (45 s).** Strong zero-shot prompted masks; dependence on localization; training helps detection, not necessarily SAM decoder; future external-domain zero-shot test and segmentation-to-robotic integration.

**Demo fallback:** keep a 30–45 s pre-recorded screen capture so GPU cold start or Streamlit failures don't disrupt the defense. No fabricated visuals or metrics; cite Fraunhofer, Kirillov, and Rother on a final reference footer.
