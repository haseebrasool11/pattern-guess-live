# Shuru yahan se karo

Aik command aik waqt mein. Har command ke baad Enter dabao aur ruko.

## 1. Libraries install karo
Agar pehle se install hain to ye step chhor do.

```
py -m pip install opencv-python numpy mediapipe
```

Agar mediapipe par error aaye ke wheel nahi mila, to ruk jao.
Python 3.14 par mediapipe dair se aata hai, shayad Python 3.12
lagana pare. Ghabrana nahi, hal hai.

## 2. Project chalao

```
py main.py
```

Laptop camera khulega. Screen par beech mein 3x3 grid aayega,
neeche "Tracking: THUMB" likha hoga.

Agar camera na khule ya ghalat camera khule to 0, 1, 2 daba
kar camera badal sakte ho. Ya program band karke aise chalao:

```
py main.py 1
```

## 3. Mobile sahi jagah rakho
- Mobile ki BACK laptop camera ki taraf, screen apni taraf.
  Ye sirf apna mobile, apna pattern hai
- Mobile camera se takreeban 40-50 cm door rakho
- Mobile thora terha rakho, 30-45 degree. Screen camera ko
  nazar na aaye, lekin anguthay ka sira kinare se dikhe.
  Phone bilkul seedha hoga to angutha peeche chhup jayega
  aur guess ghalat hoga
- Roshni tez aur saaf ho, peeche saada background ho
- Kohni table par tika lo taake mobile hile na
- Tasveer dekho: setup-diagram.png

## 4. Calibration karo
- C dabao. Screen par "CALIBRATION" likha aayega
- Arrows ya W A S D se poora grid phone ke dots ke upar le jao
- [ ] se width theek karo, ; ' se height, + - se poora size
- Koi aik dot phir bhi idhar udhar ho to 1-9 daba kar woh
  point select karo, arrows se sirf woh hilao. 0 dabane se
  wapas poora grid select ho jata hai
- Mouse se point pakar kar drag bhi kar sakte ho
- Screen par upar wali row ke number 3 2 1 honge. Ye ghalti
  nahi hai, camera back dekhta hai is liye left-right ulta
  hai, number phone ke asal dot ke hisaab se likhe hain
- Grid dots par baith jaye to Enter dabao, confirm ho jayega.
  Ghalti ho jaye to Esc dabao, purana grid wapas aa jayega

## 5. Pattern banao
- SPACE dabao, recording shuru
- Apna pattern banao, bohat tez na banao
- SPACE dobara dabao, pehla guess screen par aayega
- Ghalat ho to N dabao, doosra guess. Phir bhi ghalat to N
  dobara, teesra guess
- R = reset, Q = band
- Default angutha (thumb) track hota hai. Index finger se
  pattern banao to T dabao, "Tracking: INDEX" ho jayega

## Agar guess ghalat aaye
- Calibration dots par sahi baithi thi? C daba kar dobara dekho
- Angutha mobile ke peeche chhup raha tha? Angle zyada terha karo
- Mobile hila to nahi? Kohni table par tika lo
- Roshni kam thi? Tez roshni mein try karo
- Pattern bohat tez banaya? Thora aahista banao

Note: `hand_landmarker.task` model file main.py ke sath rakho,
delete na karo. Na ho to program pehli dafa khud download kar lega.
