# -*- coding: utf-8 -*-
"""Driver: regenerate every table file of the Neurocomputing supplement (build/tables/nc_s_*.tex).
Runs the part scripts nc_supp_tables_f1..f11.py (E30-E39 tables) and nc_supp_map.py (number maps).
Usage: python nc_supp_tables.py [--new-aux PATH]   (the number map is built only when the aux file of a compiled
supplement is given). Tables are written to build/tables/."""
import os, subprocess, sys
here = os.path.dirname(os.path.abspath(__file__))
extra = sys.argv[1:]
for name in ['nc_supp_tables_f1.py', 'nc_supp_tables_f2.py', 'nc_supp_tables_f3.py', 'nc_supp_tables_f4.py', 'nc_supp_tables_f5.py', 'nc_supp_tables_f6.py', 'nc_supp_tables_f7.py', 'nc_supp_tables_f8.py', 'nc_supp_tables_f9.py', 'nc_supp_tables_f10.py', 'nc_supp_tables_f11.py', 'nc_supp_map.py']:
    if name == 'nc_supp_map.py' and '--new-aux' not in extra:
        print('== skipped nc_supp_map.py (needs --new-aux <supplement .aux>)')
        continue
    print('==', name)
    a = extra if name == 'nc_supp_map.py' else []
    r = subprocess.run([sys.executable, os.path.join(here, name)] + a, cwd=here)
    if r.returncode:
        sys.exit('failed: ' + name)
