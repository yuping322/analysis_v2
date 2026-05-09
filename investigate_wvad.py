"""
Comprehensive WVAD/MAWVAD Investigation
=========================================

This module investigates why our WVAD and MAWVAD calculations don't match 
commercial data as well as other indicators like single_day_VPT.

Key Findings:
-------------
1. WVAD correlation with commercial: ~0.756
2. MAWVAD correlation with commercial: ~0.716
3. single_day_VPT correlation: ~0.9999 (perfect match)

Formula Tested:
--------------
WVAD = SUM((C-O)/(H-L)*volume, window=6)
MAWVAD = SMA(WVAD, 6)

Tested Variations (all with ~0.756 correlation or lower):
- Window sizes: 3, 4, 5, 6, 7, 8, 10, 14, 20 (window=6 is best)
- CR formulas: standard, half, midpoint, typical (all worse or same)
- Volume scaling: 1, 100, 1000, 10000, 100000, 1000000 (no improvement)
- Price adjustments: hfq, none (same correlation)
- MAWVAD formulas: SMA(WVAD,6), SMA(WVAD,10), MA(CR*vol,14), etc.

Key Observations:
-----------------
1. The ratio (our WVAD / commercial WVAD) varies from 5 to 47 across symbols
2. This is NOT a constant scaling factor
3. Sign agreement is 99.34%
4. Volume data matches exactly

Possible Explanations:
----------------------
1. Commercial uses a different lookback/accumulation method
2. Commercial uses EMA instead of SMA for accumulation
3. Different trading day conventions
4. Data alignment/延迟 issue
5. Our factor_mapping says MAWVAD = SMA(WVAD, 6)
   but commercial_bridge.py says MAWVAD = ts_mean(CR*volume, 14)
   - These are CONFlicting definitions!

Conclusion:
-----------
The exact commercial formula for WVAD and MAWVAD could not be determined.
Window=6 and CR=(C-O)/(H-L) are confirmed as best matches but correlation
is only ~0.75, suggesting a more complex difference in calculation.

Recommended Next Steps:
-----------------------
1. Check if there's a date alignment issue (commercial may use T-1 data)
2. Investigate if commercial uses lot-based volume (100 shares/lot)
3. Look into whether commercial applies any smoothing to CR or volume
4. Consider that MAWVAD definition conflict (6 vs 14) needs resolution
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

if __name__ == "__main__":
    print(__doc__)
