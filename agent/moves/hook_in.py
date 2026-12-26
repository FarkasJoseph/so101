def hook_in(x, y, to=318, name='domino'):
    "Pulls a flat domino near (x, y) mm nearer, to `to` mm from the base, with the closed fingertips behind its far side: for one 33 to 37 cm out on which drag() slips."
    t=look_closer(name,x,y)
    r=float(np.hypot(t['x'],t['y'])); w=np.arctan2(t['y'],t['x']); a=np.radians(t['turn'])-w
    half=abs(t['long']/2*np.cos(a))+abs(t['wide']/2*np.sin(a))
    p=lambda q,z:(q*np.cos(w),q*np.sin(w),z)
    far=r+half+12; end=to+min(half,16)+6
    jaws(0)
    for ti in range(10,71,6):
        try:
            reach(*p(far,45),ti); reach(*p(far,12),ti); break
        except Exception: pass
    else: raise RuntimeError("the fingertips don't get behind it")
    print("hooks behind it with the hand tilted by", ti)
    stroke([p(far,12),p(far,4),p(end,4),p(end,45)],tilt=ti,speed=40)
