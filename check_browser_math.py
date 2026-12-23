"""Cross-check the inline browser maths with NumPy. Needs Node.js."""
import json
from pathlib import Path
import subprocess
import numpy as np
from demo import measure

js = Path('index.html').read_text().split('<script>')[1].split('const slider')[0]
js += 'console.log(JSON.stringify(Array.from({length:361},(_,i)=>measure(i-180))))'
actual = json.loads(subprocess.check_output(['node','-e',js]))
expected = [measure(np.deg2rad(d)).T for d in range(-180,181)]
np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
print('361 angles agree with NumPy and pass analytic checks.')
