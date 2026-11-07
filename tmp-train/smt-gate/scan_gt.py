import glob, os, re
for f in sorted(glob.glob('data-gen/score-corpus/gate20/ground-truth/*.musicxml')):
    x = open(f, encoding='utf-8').read()
    n_tuplet = len(re.findall(r'<tuplet', x))
    n_chord = len(re.findall(r'<chord', x))
    n_backup = len(re.findall(r'<backup>', x))
    n_grace = len(re.findall(r'<grace', x))
    n_alter = len(re.findall(r'<alter>', x))
    print(os.path.basename(f), 'tuplet:', n_tuplet, 'chord:', n_chord, 'backup:', n_backup, 'grace:', n_grace, 'alter:', n_alter)
