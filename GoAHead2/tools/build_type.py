"""Generate the original GoAHead Block display face using the standard library.
Outlines are defined on a 10 x 12 design grid. The HUD uses tabular figures.
"""
from math import hypot
from pathlib import Path
from struct import pack, unpack

# Each space separates contours. Interior outlines are holes.
OUTLINES = {
    "0": "20,80,a2,aa,8c,2c,0a,02 33,39,79,73",
    "1": "12,50,80,89,a9,ac,1c,19,49,44,15",
    "2": "00,80,a2,a5,86,37,39,a9,ac,0c,06,25,74,73,03",
    "3": "00,80,a2,a5,86,a7,aa,8c,0c,09,79,77,27,25,75,73,03",
    "4": "30,60,36,66,62,92,96,a6,a9,99,9c,6c,69,09,06",
    "5": "00,a0,a3,33,35,85,a7,aa,8c,0c,09,79,77,07",
    "6": "20,a0,a3,33,35,85,a7,aa,8c,2c,0a,02 37,39,79,77",
    "7": "00,a0,a3,5c,1c,63,03",
    "8": "20,80,a2,a5,86,a7,aa,8c,2c,0a,07,26,05,02 33,35,75,73 37,39,79,77",
    "9": "20,80,a2,aa,8c,0c,09,79,77,27,05,02 33,35,75,73",
    "A": "30,80,bc,8c,7a,4a,3c,0c 54,47,77,64",
    "B": "00,80,a2,a5,86,a7,aa,8c,0c 33,35,75,73 37,39,79,77",
    "C": "20,a0,a3,33,39,a9,ac,2c,0a,02",
    "D": "00,70,a3,a9,7c,0c 33,39,69,78,74,63",
    "E": "00,90,93,33,35,85,87,37,39,99,9c,0c",
    "F": "00,90,93,33,35,85,88,38,3c,0c",
    "G": "20,a0,a3,33,39,79,77,57,55,a5,ac,2c,0a,02",
    "H": "00,30,35,75,70,a0,ac,7c,78,38,3c,0c",
    "I": "00,30,3c,0c",
    "J": "20,90,9a,7c,2c,0a,07,37,39,69,63,23",
    "K": "00,30,35,70,b0,66,bc,7c,48,39,3c,0c",
    "L": "00,30,39,89,8c,0c",
    "M": "00,30,65,90,c0,cc,9c,96,6a,36,3c,0c",
    "N": "00,30,76,70,a0,ac,7c,36,3c,0c",
    "O": "20,80,a2,aa,8c,2c,0a,02 33,39,79,73",
    "P": "00,80,a2,a6,88,38,3c,0c 33,35,75,73",
    "Q": "20,80,a2,a9,bc,2c,0a,02 33,39,69,67,77,73",
    "R": "00,80,a2,a6,87,bc,7c,48,38,3c,0c 33,35,75,73",
    "S": "20,a0,a3,33,34,86,a8,aa,8c,0c,09,79,78,26,04,02",
    "T": "00,b0,b3,73,7c,4c,43,03",
    "U": "00,30,39,79,70,a0,aa,8c,2c,0a",
    "V": "00,30,57,67,80,b0,8c,3c",
    "W": "00,30,47,60,80,a7,b0,e0,cc,9c,76,5c,2c",
    "X": "00,40,54,70,b0,76,bc,7c,58,4c,0c,46",
    "Y": "00,40,55,75,90,d0,88,8c,5c,58",
    "Z": "00,a0,a3,49,a9,ac,0c,09,63,03",
    ".": "09,39,3c,0c",
    ":": "02,32,35,05 09,39,3c,0c",
    "/": "50,80,3c,0c",
}

def outline(spec):
    # Coordinates on either axis may exceed 9. Each node uses one hex digit per axis.
    paths = []
    for contour in spec.split():
        points = [(38 + int(v[0], 16)*55, (12-int(v[1], 16))*62) for v in contour.split(',')]
        rounded = []
        for i,(x,y) in enumerate(points):
            def toward(pt):
                dx,dy = pt[0]-x,pt[1]-y
                scale = min(.36, 43/hypot(dx,dy))
                return round(x+dx*scale), round(y+dy*scale), 1
            rounded += [toward(points[i-1]), (x,y,0), toward(points[(i+1)%len(points)])]
        paths.append(rounded)
    pts = sum(paths, [])
    xs,ys,flags = zip(*pts)
    data = pack(">5h",len(paths),min(xs),min(ys),max(xs),max(ys))
    end = -1
    for path in paths:
        end += len(path)
        data += pack(">H",end)
    data += b'\0\0' + bytes(flags)
    for axis in (xs,ys):
        prev = 0
        for value in axis:
            data += pack(">h",value-prev)
            prev = value
    return pad(data),max(xs)+38,min(xs)

def pad(data):
    return data+bytes(-len(data)%4)

def checksum(data):
    data = pad(data)
    return sum(unpack(">"+str(len(data)//4)+"I",data)) & 0xffffffff

def build():
    tables = {}
    glyphs = metrics = locations = b''
    codes = sorted(OUTLINES)
    count = len(codes)+1
    for c in ['0']+codes:
        data,width,left = outline(OUTLINES[c])
        locations += pack(">I",len(glyphs))
        glyphs += data
        metrics += pack(">Hh",626 if c.isdigit() else width,left)
    tables['glyf'] = glyphs
    tables['loca'] = locations+pack(">I",len(glyphs))
    tables['hmtx'] = metrics
    tables['head'] = pack(">4I2H2Q4h3H2h",65536,65536,0,0x5f0f3cf5,3,1000,3800000000,3800000000,0,0,820,744,1,8,2,1,0)
    tables['hhea'] = pack(">I3hH11hH",65536,880,-120,0,846,0,0,820,1,0,0,0,0,0,0,0,count)
    tables['maxp'] = pack(">I14H",65536,count,128,3,0,0,1,0,0,0,0,0,0,0,0)
    tables['post'] = pack(">IIhh5I",0x30000,0,-90,65,0,0,0,0,0)
    tables['OS/2'] = (pack(">Hh3H11h",0,615,900,5,0,650,600,0,75,650,600,0,350,60,260,0)
        +bytes(10)+pack(">4I4s3H3h2H",1,0,0,0,b'GOAH',32,ord(codes[0]),ord(codes[-1]),880,-120,0,880,120))
    ids = [ord(x) for x in codes]+[65535]
    power = 1<<(count.bit_length()-1)
    sub = pack(">7H",4,16+8*count,0,2*count,2*power,power.bit_length()-1,2*(count-power))
    bounds = pack(">"+str(count)+"H",*ids)
    sub += bounds+bytes(2)+bounds
    sub += b''.join(pack(">H",(i+1-v)&65535) for i,v in enumerate(ids[:-1]))+pack(">H",1)+bytes(count*2)
    tables['cmap'] = pack(">4HI",0,1,3,1,12)+sub
    strings = ["GoAHead Block","Black","GoAHeadBlock-Black-1","GoAHead Block Black","Version 1.0","GoAHeadBlock-Black"]
    names = pack(">3H",0,len(strings),6+12*len(strings))
    pool = b''
    for i,text in enumerate(strings):
        buf = text.encode("utf-16-be")
        names += pack(">6H",3,1,0x409,i+1,len(buf),len(pool))
        pool += buf
    tables['name'] = names+pool
    result = pack(">I4H",65536,10,128,3,32)
    payload = b''
    for tag,table in sorted(tables.items()):
        offset = 172+len(payload)
        if tag=='head':
            adjust = offset+8
        result += pack(">4sIII",tag.encode(),checksum(table),offset,len(table))
        payload += pad(table)
    font = result+payload
    font = font[:adjust]+pack(">I",(0xb1b0afba-checksum(font))&0xffffffff)+font[adjust+4:]
    target = Path(__file__).resolve().parents[1]/'assets/fonts/GoAHeadBlock.ttf'
    target.parent.mkdir(exist_ok=True)
    target.write_bytes(font)

if __name__=='__main__':
    build()

