import cv2
import face_recognition as fr


imgElon = fr.load_image_file('Elon.jpg')
imgElon = cv2.cvtColor(imgElon, cv2.COLOR_BGR2RGB)
imgElontest = fr.load_image_file('ElonTest.jpg')
imgElon = cv2.cvtColor(imgElontest, cv2.COLOR_BGR2RGB)


faceloc = fr.face_locations(imgElon)[0]
cv2.rectangle(imgElon,(faceloc[3],faceloc[0]),(faceloc[1],faceloc[2]),(0,255,0),2)

encodeElon = fr.face_encodings(imgElon)[0]
encodeElonTest = fr.face_encodings(imgElontest)[0]
#print(encodeElon)

comparacao = fr.compare_faces([encodeElon],encodeElonTest)
distancia = fr.face_distance([encodeElon],encodeElonTest)
print(comparacao,distancia)

cv2.imshow('Elon', imgElon)
cv2.imshow('Elon Test',imgElontest)


cv2.waitKey(0)
cv2.destroyAllWindows()