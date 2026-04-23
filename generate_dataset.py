import pandas as pd, random
english=['how are you today','please call me later','i am going to work','see you tomorrow']
swahili=['niko soko leo','unakula nini leo','tafadhali njoo hapa','naenda kazi sasa']
sheng=['rada ni gani','wasee mko aje','leo tunaenda base','umejam aje']
luo=['an gi tich matek','idhi nade','ber ahinya','abiro kiny']
rows=[]
for lang,data in [('English',english),('Swahili',swahili),('Sheng',sheng),('Luo',luo)]:
    for i in range(300): rows.append([random.choice(data),lang])
pd.DataFrame(rows,columns=['text','language']).to_csv('language_data.csv',index=False)