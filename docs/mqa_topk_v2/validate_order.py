"""Exhaustively compare all possible reduced seed pairs and quotient boundaries."""
for d in range(1,7):
    bias=(65535//d+1)*d
    inv=((1<<20)+d-1)//d
    for x in range(bias-65535,bias+131071):
        assert ((x*inv & ((1<<20)-1))*d)>>20==x%d
    assert (65537*65521)%d==65537%d
    for a in range(d):
        for b in range(d):
            lhs=[(((d+b-a-i*65537)*65521+b)%d) for i in range(d)]
            rhs=[(bias+2*b-a-i*65537)%d for i in range(d)]
            assert lhs==rhs and len(set(lhs))==d
    print('OK',d,'regular pages,',d*d,'residue pairs,',196606,'possible numerators')
