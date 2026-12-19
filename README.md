# Pattern Guess Live

Hi, I am Haseeb Rasool. I am a BS Robotics and Artificial
Intelligence student at University of Lahore.

I made this small project to learn hand tracking. Camera mere
mobile ki back dekhta hai jab main apna pattern banata hoon, aur
system anguthay (thumb) ki harkat se guess karta hai ke pattern
kya tha. Guess aik aik karke aata hai. Pehla ghalat ho to N dabao,
doosra aayega, phir teesra.

Ye sirf mere apne mobile aur apne pattern ke liye hai, seekhne
ke liye banaya hai. Kisi aur ke mobile par use karna is ka
maqsad nahi hai.

## Kaise kaam karta hai
- OpenCV laptop camera se live video leta hai
- MediaPipe anguthay ka sira track karta hai (landmark 4),
  kyunke main pattern anguthay se kholta hoon. T dabane se
  index finger (landmark 8) par switch ho jata hai
- Pehle C daba kar calibration karni hai: screen wala 3x3 grid
  keyboard se phone ke 9 dots par set karo
- SPACE dabao, pattern banao, dobara SPACE dabao. Ungli ka
  rasta record ho jata hai
- System us rastay ko saare legal Android patterns se milata
  hai aur sab se qareeb wala pattern guess karta hai
- Camera phone ki back dekhta hai, is liye left-right ulta
  hota hai. Guess ka number phone ke asal dot ke hisaab se
  aata hai (1 ki jagah 3 nahi aayega, ye fix hai). Screen par
  grid ke number bhi isi hisaab se hain, upar wali row 3 2 1
  nazar aayegi, ghabrana nahi

## Chalana kaise hai
START-HERE.md parho, wahan step by step likha hai. Short mein:

```
py -m pip install opencv-python numpy mediapipe
py main.py
```

Mobile ki back camera ki taraf, screen apni taraf. Mobile
camera se takreeban 40-50 cm door rakho, thora terha 30-45
degree, taake screen camera ko nazar na aaye lekin anguthay
ka sira kinare se dikhe. Roshni achi ho.

## Keys
- C = calibration shuru karo
- SPACE = recording start/stop (stop par pehla guess)
- N = agla guess
- T = thumb / index finger badlo (default thumb)
- R = reset
- 0/1/2 = camera badlo (calibration ke bahir)
- Q = band

Calibration ke andar:
- Arrows ya W A S D = poora grid hilao (bara W A S D = tez)
- [ ] = grid ki width kam / zyada
- ; ' = grid ki height kam / zyada
- + - = poora grid bara / chhota
- 1-9 = aik point select karo, phir arrows se sirf woh hilao
- 0 = wapas poora grid select karo
- Mouse se point pakar kar drag bhi kar sakte ho
- Enter = confirm, Esc = cancel

## Sach wali baat (accuracy)
Scoring wala hissa synthetic (nakli) raston par test hai aur
wahan sahi kaam karta hai. Lekin asal camera par accuracy
setup par hai, guarantee koi nahi.

- Phone bilkul seedha rakha to angutha phone ke peeche chhup
  jayega, camera ko sira nazar nahi aayega, guess ghalat hoga.
  Isi liye 30-45 degree terha angle zaroori hai
- Roshni kam ho ya calibration dots par sahi na baithi ho to
  bhi guess ghalat hoga
- Pattern bohat tez banaya to rasta adhoora record hoga

Ye seekhne wala project hai, koi tayyar product nahi hai.

## Files
- main.py = camera, tracking, calibration, guess screen par
- pattern_scorer.py = rastay ko patterns se milane wala hisaab
- pin-version/ = purana PIN wala version, alag rakha hai
- demo-output.png = demo ki tasveer (synthetic rasta hai,
  asal camera ki recording nahi)

Note: naye mediapipe mein purana `mp.solutions` khatam ho gaya
hai, is liye main.py naya Tasks wala tareeka bhi use karta hai.
`hand_landmarker.task` model file zip ke sath hai, usay main.py
ke sath hi rakho, delete na karo. Na ho to program pehli dafa
khud download kar lega. GitHub par ye model file upload nahi
karni, .gitignore mein likha hai, wahan se download ho jayegi.

Agar Python 3.14 par mediapipe install na ho, to Python 3.12
lagana parega, kyunke mediapipe ke naye python versions dair
se aate hain.
