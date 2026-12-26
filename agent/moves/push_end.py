def push_end(x, y, heading, side, far=45, name='domino'):
    "Turns a flat domino near (x, y) mm by pushing one short end sideways with the closed jaws. heading: about which way the OTHER end points, in deg; side: 1 to turn it clockwise, -1 anticlockwise; far: how many mm it pushes. Returns how it lies then."
    t=look_closer(name,x,y)
    h=heading+((t['turn']-heading+90)%180-90)
    a=np.radians(h); u=np.array([np.cos(a),np.sin(a)]); n=side*np.array([-u[1],u[0]])
    e=np.array([t['x'],t['y']])-19*u
    s=e-26*n; g=s+far*n
    jaws(0); reach(s[0],s[1],70); reach(s[0],s[1],5)
    stroke([(*s,5),(*g,5)],speed=60); reach(g[0],g[1],80)
    t=look_closer(name,*(np.array([t['x'],t['y']])+8*n))
    print("it lies at x %.0f y %.0f, turn %.0f now" % (t['x'],t['y'],t['turn']))
    return t
