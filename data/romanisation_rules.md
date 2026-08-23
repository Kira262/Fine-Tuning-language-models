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
| which one | `kayu` | kai, kevu |
| like / prefer | `pasand` | game (unless an existing like-seed) |
| you (dative, to you) | `tamne` | tame (unless nominative) |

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
| which one | `kaunsa` / `kaunsi` | konsa, kaun |
| like / prefer | `pasand` | pasandida, accha lagta |

## Numbers (when converted)

| English | Gujarati | Hindi |
| --- | --- | --- |
| two | `be` | `do` |
| three | `tran` | `teen` |
| four | `char` | `char` |
| five | `paanch` | `paanch` |
| ten | `das` | `das` |

## Conversational fillers (locked spellings)

Use these in natural 1–3 sentence replies. Do not invent alternate spellings.

| English | Gujarati | Hindi | Do not use |
| --- | --- | --- | --- |
| yes | `Haan` | `Haan` | Han, Haanji as default |
| no | `Naa` | `Naa` | Nahi as a standalone no in Gujarati |
| a bit / a little | `thoda` | `thoda` | thodu, thoda sa (unless Hindi seed) |
| now / right now | `abhi` | `abhi` | have, hun |
| quickly / soon | `jaldi` | `jaldi` | jaldii, turant as default |
| when | `kyare` | `kab` | kyar, kabhi |
| why | `kyu` | `kyu` | kyun, kiyun |
| okay / alright | `theek` | `theek` | thik, theek hai as every opener |
| just | `bas` | `bas` | bass |
| come on / so | `chalo` | `chalo` | chaloji |
| hey / oh | `arre` | `arre` | arey, arrey |
| sir/formal particle | `ji` | `ji` | jee |
| brother (casual) | `bhai` | `bhai` | bhaiya as default |
| meaning / I mean | `matlab` | `matlab` | mtlb |
| no problem | `koi vaandho nathi` | `koi baat nahi` | koi problem nahi as default |
| sorry | `Sorry` (keep English) | `Sorry` (keep English) | maaf, kshama |
| thanks | `Thanks` or `Aabhar` | `Thanks` or `Shukriya` | dhanyavad |
| one minute | `ek minute` | `ek minute` | ek min, 1 min |
| wait | `wait karo` | `wait karo` | ruko as default |
| done | `thai gayu` | `ho gaya` | thatu gayu |
| tomorrow | `kal` | `kal` | kale |
| today | `aaje` | `aaj` | aaj (Gujarati), aaje (Hindi) |
| later | `pachhi` | `baad me` | pacchi, baadmein |
| really | `kharu` | `sach me` | sachme |
| also | `pan` | `bhi` | pnn |
| then / so | `to` | `to` | toh |
| right? (tag) | `ne` | `na` | nei |
