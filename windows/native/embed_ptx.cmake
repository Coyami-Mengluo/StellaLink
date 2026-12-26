file(READ "${SOURCE}" ptx)
file(WRITE "${DEST}" "R\"stella(\n${ptx}\n)stella\"")
