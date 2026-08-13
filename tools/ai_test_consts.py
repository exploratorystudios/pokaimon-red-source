import re
def parse(path):
    vals={}; cur=0
    for l in open(path):
        l=l.split(';')[0]
        m=re.match(r'\s*const_def\s*(\S+)?',l)
        if m:
            cur=int(m.group(1).replace('$','0x'),0) if m.group(1) else 0; continue
        m=re.match(r'\s*const_next\s+(\S+)',l)
        if m: cur=int(m.group(1).replace('$','0x'),0); continue
        m=re.match(r'\s*(?:const|trainer_const)\s+(\w+)',l)
        if m: vals[m.group(1)]=cur; cur+=1; continue
        if re.match(r'\s*const_skip',l): cur+=1
    return vals
MOVES=parse('/home/thewindmage/Downloads/pokered-master/constants/move_constants.asm')
TYPES=parse('/home/thewindmage/Downloads/pokered-master/constants/type_constants.asm')
TRAINERS=parse('/home/thewindmage/Downloads/pokered-master/constants/trainer_constants.asm')
