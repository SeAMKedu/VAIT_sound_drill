[![DOI](https://zenodo.org/badge/github/1491253260.svg)](https://doi.org/10.5281/zenodo.25051955)
  
![Älykkäät teknologiat](https://storage.googleapis.com/seamk-production/2022/04/2b1d63e0-alykkaat-teknologiat_highres_2022-768x336.jpg)

![Etelä-Pohjanmaan liitto](https://github.com/SeAMKedu/VAIT-tekoaly-rag/raw/refs/heads/main/kuvat/EPLiitto_logo_vaaka_vari.jpg)

![Euroopan unionin osarahoittama](https://github.com/SeAMKedu/VAIT-tekoaly-rag/raw/refs/heads/main/kuvat/FI_Co-fundedbytheEU_RGB_POS.png)

# sound-drill-ml

**Poranterien porausäänen analysointi ja visualisointi Pythonilla.**

Sound Drill ML käsittelee WAV-äänitteitä, laskee äänen voimakkuuteen ja taajuusrakenteeseen liittyviä ominaisuuksia, muodostaa Log-Mel-spektrogrammeja ja tallentaa analyysin tulokset kuvaajina sekä NumPy-matriiseina (`.npy`). Ohjelma ei vielä kouluta koneoppimismallia eikä tunnista poranterän kuntoa automaattisesti.

## Julkaisun historiatiedot

| pvm | Muutokset | Tekijä |
|---|---|---|
| 10.12.2026 | Julkaisu GitHubiin | Saku Kaarlejärvi |


## Sisällysluettelo

- [Teknologiapilotti](#teknologiapilotti)
- [Hanketiedot](#hanketiedot)
- [Kuvaus](#kuvaus)
- [Tavoitteet](#tavoitteet)
- [Toimenpiteet](#toimenpiteet)
- [Ohjelman rakenne](#ohjelman-rakenne)
- [Asennus ja käyttö](#asennus-ja-käyttö)
- [Äänianalyysin asetukset](#äänianalyysin-asetukset)
- [Tulokset](#tulokset)
- [Koneoppimisaineisto](#koneoppimisaineisto)
- [Käyttöhuomiot](#käyttöhuomiot)
- [Lisenssi](#lisenssi)
- [Tekijät](#tekijät)

## Teknologiapilotti

vAI:lla tuottavuutta? —hankkeen työpaketissa 2 toteutetaan yrityslähtöisiä tuottavuuspilotteja. Tässä pilotissa tutkitaan poranterän kulumisen arviointia porausäänen analysoinnilla ja tuotetaan aineistoa koneoppimisen hyödyntämiseen.

## Hanketiedot

- **Hankkeen nimi:** vAI:lla tuottavuutta?
- **Rahoittaja:** Euroopan unionin osarahoittama; Euroopan aluekehitysrahasto (EAKR), Etelä-Pohjanmaan liitto.
- **Toteuttajat:** Päätoteuttaja Seinäjoen Ammattikorkeakoulu Oy; osatoteuttajat Tampereen korkeakoulusäätiö sr ja Vaasan yliopisto.
- **Aikataulu:** 1.8.2024–31.12.2026.

## Kuvaus

Ohjelma tunnistaa automaattisesti `sounds_cut/`-hakemiston `.wav`-tiedostot. Äänitteet ladataan monona, näytteistetään 16 kHz:n taajuuteen ja huippunormalisoidaan erikseen. Ohjelma ei automaattisesti poista hiljaisuutta tai kohdista poraustapahtumien alkuhetkiä.

Ääni jaetaan päällekkäisiin analyysisegmentteihin. **`chunk_audio()`-toteutuksessa segmenttiä lyhyemmät, ei-tyhjät tallenteet täydennetään lopusta nollilla** yhden segmentin mittaisiksi. Tyhjä tallenne aiheuttaa virheen, jonka tiedostokohtainen käsittely ohittaa.

Segmenteistä lasketaan Log-Mel-spektrogrammit, RMS, spektrin keskipiste, spektrin kaistanleveys ja neljän taajuusalueen tehot. Koko äänitteestä lasketaan lisäksi oma, todellista aikajanaa kuvaava Log-Mel-spektrogrammi ja etsitään spektrihuippuja.

## Tavoitteet

- Havainnollistaa porausäänen voimakkuuden ja taajuussisällön vaihtelua.
- Verrata eri WAV-tallenteiden ääniominaisuuksia ilman kiinteitä tiedostonimiä.
- Tuottaa kuvaajia koko tallenteesta ja yksittäisistä analyysisegmenteistä.
- Tallentaa Log-Mel-matriisit mahdollista koneoppimista varten.

## Toimenpiteet

1. Tallennetaan porausääni WAV-muotoon ja sijoitetaan tiedostot `sounds_cut/`-hakemistoon.
2. Luetaan ja normalisoidaan äänitteet.
3. Jaetaan ääni analyysisegmentteihin; lyhyet tallenteet täydennetään nollilla.
4. Lasketaan ääniominaisuudet, Log-Mel-spektrogrammit ja spektrihuiput.
5. Luodaan 14 kuvaajatiedostoa ja tallennetaan koneoppimisaineisto `.npy`-muotoon.

## Ohjelman rakenne

| Tiedosto | Tehtävä |
|---|---|
| `config.py` | Hakemistopolut, analyysiasetukset ja WAV-tiedostojen automaattinen tunnistus. |
| `main.py` | Käsittelyn käynnistys, yhteenveto ja tulostus. |
| `processing.py` | Äänitteiden lataus, nollatäyttö, segmentointi ja ominaisuuksien laskenta. |
| `plotting.py` | Kuvaajien muodostus ja NumPy-vienti. |
| `pyproject.toml` | Python-vaatimus, riippuvuudet ja projektin pakkausasetukset. |

```text
sound-drill-ml/
├── README.md
├── config.py
├── main.py
├── processing.py
├── plotting.py
├── pyproject.toml
├── sounds_cut/          # Syötettävät WAV-tiedostot
├── processed_sounds/    # Luodut NPY-matriisit
└── plotted_images/      # Luodut PNG-kuvaajat
```

## Asennus ja käyttö

### Vaatimukset

- Python 3.13.15 tai uudempi (`pyproject.toml`-vaatimuksen mukaan).
- [uv](https://docs.astral.sh/uv/) riippuvuuksien ja virtuaaliympäristön hallintaan.
- WAV-tiedostoja ja riittävästi tallennustilaa analyysituloksille.

`pyproject.toml`-tiedostossa määritellyt riippuvuudet ovat `librosa`, `matplotlib`, `numpy`, `scipy` ja `soundfile`.

### Asennus

```bash
git clone <REPOSITORION-OSOITE>
cd <PROJEKTIN-HAKEMISTO>
uv sync
```

Olemassa olevaa projektia ei tarvitse alustaa uudelleen `uv init`-komennolla.

### Äänitiedostojen lisääminen

Luo tarvittaessa `sounds_cut/` ja lisää sinne esimerkiksi:

```text
sounds_cut/
├── mittaus_01.wav
├── mittaus_02.wav
└── mittaus_03.wav
```

Tiedostonimi ilman `.wav`-päätettä toimii analyysin tunnisteena. Kuntoluokkia tai vertailtavia tiedostonimiä ei tarvitse määritellä `config.py`-tiedostoon.

### Ohjelman käynnistäminen

```bash
uv run python main.py
```

Kuvaajat tallentuvat `plotted_images/`-hakemistoon ja Log-Mel-matriisit `processed_sounds/`-hakemistoon.

## Äänianalyysin asetukset

Nykyisessä `config.py`-tiedostossa ovat käytössä seuraavat arvot:

| Asetus | Arvo | Merkitys |
|---|---|---|
| `SR` | `16000` | Näytteenottotaajuus, 16 kHz. |
| `WINDOW_SEC` | `5` | Analyysisegmentin pituus, 5 s. |
| `OVERLAP_SEC` | `2.5` | Päällekkäisyys, 2,5 s (50 %). |
| `N_PEAKS` | `10` | Haettavien spektrihuippujen enimmäismäärä. |
| `N_MELS` | `128` | Mel-kaistojen määrä. |

Segmentit alkavat 2,5 sekunnin välein. `config.py` sisältää myös kommentoidun vaihtoehdon lyhyille porausäänille:

```python
SR = 16000
WINDOW_SEC = 1.0
OVERLAP_SEC = 0.5
N_MELS = 128
```

**Yhden sekunnin asetukset eivät ole vielä aktiivisia.** Nollatäyttö toimii myös nykyisellä viiden sekunnin asetuksella, mutta hyvin lyhyessä äänitteessä suuri osa analyysisegmentistä on silloin täytettä.

`processing.py` käyttää tällä hetkellä Log-Mel-spektrogrammille:

```python
S = librosa.feature.melspectrogram(
    y=y, sr=sr, n_mels=n_mels, n_fft=2048, hop_length=512
)
return librosa.power_to_db(S, ref=1.0)
```

FFT-ikkuna on 2048 näytettä (128 ms) ja spektrogrammin aika-askel 512 näytettä (32 ms). Vaihtoehtoiset `n_fft=512` ja `hop_length=128` on mainittu koodissa, mutta niitä ei käytetä nykyisessä laskennassa.

Kiinteä `ref=1.0` säilyttää saman tallenteen segmenttien suhteellisia tasoeroja, mutta äänitteiden latausvaiheen huippunormalisointi estää alkuperäisten absoluuttisten äänenvoimakkuuksien suoran vertailun.

## Tulokset

Ohjelma muodostaa 14 kuvaajatiedostoa:

| Kuva | Sisältö |
|---|---|
| `waveforms.png` | Ensimmäisen segmentin aaltomuodot. |
| `spectra.png` | Tehospektrin keskiarvo enintään kymmenestä ensimmäisestä segmentistä. |
| `full_spectrogram.png` | Koko äänitteen Log-Mel-spektrogrammi todellisella aikajanalla. |
| `mfcc.png` | 13 MFCC-kerrointa enintään 20 ensimmäisestä segmentistä; yhteinen väriasteikko. |
| `mel_comparison.png` | Tallenteiden ensimmäisten segmenttien Log-Mel-spektrogrammit. |
| `difference_spectrogram.png` | Kaikkien tallenneparien keskimääräiset Log-Mel-spektrogrammit ja niiden erotukset. |
| `drilling_segmentation.png` | Segmenttikohtainen keskimääräinen spektriteho ja tilastollinen kynnysarvo. |
| `feature_trends.png` | RMS:n, spektrin keskipisteen ja kaistanleveyden ajallinen vaihtelu. |
| `band_power.png` | Keskimääräinen teho taajuusalueilla 0–500, 500–1500, 1500–4000 ja 4000–8000 Hz. |
| `comparison_radar.png` | Normalisoitujen yhteenvetomittareiden vertailu (nykykoodissa suorakulmaisilla akseleilla). |
| `feature_histograms.png` | RMS:n, spektrin keskipisteen ja kaistanleveyden jakaumat. |
| `correlation_heatmap.png` | Kolmen ääniominaisuuden korrelaatiomatriisit. |
| `feature_map.png` | Ensimmäisen segmentin Log-Mel-spektrogrammi ja NumPy-viennin yhteydessä muodostuva kuva. |
| `segmentation_check.png` | Ensimmäisen segmentin 0,1 sekunnin RMS-arvot. |

### Tallenteiden automaattinen vertailu

`difference_spectrogram.png` muodostaa kaikki yksilölliset tallenneparit automaattisesti (`itertools.combinations`). Kolmesta äänitteestä muodostuu kolme vertailuparia. Kussakin vertailussa näytetään kahden tallenteen keskimääräiset Log-Mel-spektrogrammit sekä niiden itseisarvoinen erotus. Parin spektrogrammeilla on sama väriasteikko ja kaikkien parien erotuskuvissa sama enimmäisarvo (`max_diff`).

Vaaka-akseli kuvaa aikaa **yhden analyysisegmentin sisällä**, ei koko äänitteen etenemistä. Kuva ei yksinään määritä poranterän kuntoluokkaa.

## Koneoppimisaineisto

Ohjelma tallentaa kustakin käsitellystä äänitteestä:

```text
processed_sounds/<tallenteen_nimi>_features.npy
```

Tiedosto sisältää `float32`-muotoisen NumPy-taulukon:

```text
(segmenttien_maara, mel_kaistat, aikaikkunat)
```

Nykyisellä viiden sekunnin segmentillä yhden Log-Mel-matriisin koko on tyypillisesti **128 × 157**. Esimerkiksi:

```python
import numpy as np

features = np.load("processed_sounds/mittaus_01_features.npy")
print(features.shape)
```

Näitä matriiseja voidaan käyttää koneoppimismallin syötteinä. Sovellus ei kuitenkaan sisällä mallin koulutusta, kuntoluokkamerkintöjä eikä luokittelua.

## Käyttöhuomiot

- **Lyhyet äänitteet:** alle `WINDOW_SEC`-pituiset, ei-tyhjät tallenteet täydennetään lopusta nollilla. Tyhjä äänitiedosto aiheuttaa `ValueError`-virheen, ja `process_all_sounds()` ohittaa sen. Nollatäyttö ei tarkoita, että ohjelma tunnistaisi yksittäiset poraustapahtumat pitkästä äänitteestä.
- **Äänitteiden kohdistus:** automaattista hiljaisuuden poistoa tai porausten aloitushetkien tunnistusta ei ole.
- **Äänenvoimakkuus:** jokainen WAV-tallenne huippunormalisoidaan erikseen.
- **Spektrogrammien tulkinta:** keskimääräiset segmenttispektrogrammit eivät kuvaa koko tallenteen aikajärjestystä. Koko tallenteen eteneminen näkyy `full_spectrogram.png`-kuvassa.
- **Vertailu:** äänitteiden erot voivat johtua poranterän kunnon lisäksi myös työstettävästä materiaalista, työstöparametreista ja mittausolosuhteista.

## Lisenssi

MIT-lisenssi (katso [LICENSE](LICENSE)). Tekijänoikeudet (c) Seinäjoen ammattikorkeakoulu.

## Tekijät

**Saku Kaarlejärvi**  
Seinäjoen ammattikorkeakoulu (SeAMK)
