"""Serbian checks on text written for this probe: OCR per script, LM PMI, orientation heuristic."""
import sys
from pathlib import Path
import numpy as np
import pymupdf

CYR = ("Влада Републике Србије донела је одлуку о изменама и допунама уредбе о условима "
       "за доделу подстицаја пољопривредним газдинствима. Захтев се подноси надлежном "
       "министарству у року од тридесет дана од дана ступања на снагу ове одлуке, уз доказ "
       "о упису у регистар и потврду пословне банке о отвореном наменском рачуну. Средства "
       "ће бити исплаћена до краја текуће године, у складу са расположивим буџетским лимитом. "
       "Општинска управа дужна је да о донетим решењима обавести подносиоце захтева писаним путем.")
LAT = ("Na osnovu člana 32. Zakona o lokalnoj samoupravi, Skupština grada na sednici održanoj "
       "petnaestog marta donela je odluku o utvrđivanju visine naknade za korišćenje javnih "
       "površina. Naknada se plaća mesečno, najkasnije do petnaestog u mesecu za prethodni mesec, "
       "na račun propisan za uplatu javnih prihoda. Obveznik koji ne plati naknadu u roku dužan "
       "je da plati i zakonsku zateznu kamatu, a nadležni organ pokreće postupak prinudne naplate.")

def make(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    for name, text in [("cyr", CYR), ("lat", LAT)]:
        doc = pymupdf.open(); page = doc.new_page()
        page.insert_font(fontname="tnr", fontfile="/System/Library/Fonts/Supplemental/Times New Roman.ttf")
        page.insert_textbox(pymupdf.Rect(72, 72, 540, 760), (text + "\n\n") * 3, fontname="tnr", fontsize=12)
        doc.save(out / f"probe_{name}.pdf")

if __name__ == "__main__":
    make(Path(sys.argv[1]))
