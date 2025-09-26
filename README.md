# Session 6 - Assignment
-------------------------------------
## Model 1
**Target:** Simple CNN baseline with <20k params.  
**Results:**  
- Best Accuracy: **96.79%**  
- Parameters: ~6k  
- Epochs: 15  
**Analysis:**  
Basic CNN underfits; good start but not enough for target.  


## Model 2
**Target:** Improve accuracy with BN + Dropout, <15k params.  
**Results:**  
- Best Accuracy: **98.54%**  
- Parameters: ~7.1k  
- Epochs: 15  
**Analysis:**  
BN + Dropout improved stability, reached 98.5%. Still below target.  


## Model 3 (Final)
**Target:** Achieve ≥99.4%, ≤15 epochs, ≤8000 params.  
**Results:**  
- Best Accuracy: **99.41%**  
- Parameters: ~7.6k  
- Epochs: 15  
**Analysis:**  
Depthwise Separable Convs, GAP, BN, and tuned Dropout pushed model above 99.4% consistently. Meets all criteria.  

---

## Appendix: Receptive Field
- Model 1 RF: 11x11  
- Model 2 RF: 19x19  
- Model 3 RF: 23x23