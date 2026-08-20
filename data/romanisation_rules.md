# Romanisation contract

This file is the single spelling source of truth. A 90M model cannot
reconcile `che` vs `chhe`. If you add data, match these forms exactly.

Task: English → **code-mixed romanised** Gujarati (Gujlish) or Hindi
(Hinglish). Not native-script translation.

- Convert grammar / function words.
- Keep English product names, brands, and loanwords (`products`, `cart`,
  `price`, `delivery`, `stock`).
- No Gujarati or Devanagari script in targets.
- Capitalise the first letter of every target sentence.
- End questions with `?`. Do not add a period at the end of statements.

## Gujarati (locked spellings)

| English | Use this | Do not use |
| --- | --- | --- |
| this / these | `Aa` | A, Aha |
| all (these) | `badha` | badhaan, badhaa |
| is / are | `che` | chhe, chheh |
| you (formal) | `tame` | tamne (unless dative) |
| you are | `chho` | cho, chhoo |
| I (subject) | `Hu` | Hun |
| I (want/need) | `Mane` | Maneh |
| we | `Ame` / `Amare` | Apne (ambiguous) |
| what | `su` | shu |
| where | `kyaan` | kyan, kya |
| how | `kem` | kev, kaym |
| how much | `ketlu` / `ketla` | ketluu |
| not | `nathi` | nathi, nathi |
| want | `joiye` | joiye, joye |
| good | `saru` / `sara` | saru, saaru |
| new | `navo` / `navi` / `navyu` | natu |
| show | `batavo` | batao |
| give | `aapo` | apo |
| send | `moklo` | moklo, mokil |
| buy | `kharido` | kharidlo |
| please | `Please` (keep English) | krupaya |

## Hindi (locked spellings)

| English | Use this | Do not use |
| --- | --- | --- |
| this | `Yeh` | Ye, Yea |
| that | `Woh` | Vo, Wo |
| these all | `Yeh sab` | Ye sabhi |
| is | `hai` | he, hain (singular) |
| are | `hain` | hai (plural) |
| you (formal) | `Aap` | Tum (unless informal seed) |
| I (subject) | `Main` | Mai, Mein |
| I (want/need) | `Mujhe` | Mujhko |
| we | `Hum` / `Hamare` | Humare |
| what | `kya` | kia |
| where | `kahan` | kaha, kidhar |
| how | `kaise` | kese |
| how much | `kitna` / `kitne` | kitnaa |
| not | `nahi` | nahin, nahee |
| want | `chahiye` | chahie, chaiye |
| good | `accha` / `acche` | acha, achha |
| new | `naya` / `nayi` | nayaa |
| show | `dikhao` | dikhao, dikhaao |
| give | `do` | de do (unless two-word seed) |
| send | `bhejo` | bhej do |
| buy | `kharido` | kharid lo |
| please | `Please` (keep English) | kripya |

## Numbers (when converted)

| English | Gujarati | Hindi |
| --- | --- | --- |
| two | `be` | `do` |
| three | `tran` | `teen` |
| four | `char` | `char` |
| five | `paanch` | `paanch` |
| ten | `das` | `das` |
