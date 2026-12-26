# Ember voice codec. Copyright (c) 2026 LowMesh LLC.
# SPDX-License-Identifier: CC-BY-NC-4.0
#
# Checks that this build gives exactly the bytes and the samples the reference build gave: Ember is made so that every
# machine comes to the same numbers. Run through `ctest` (see CMakeLists.txt), or by hand:
#   cmake -DEMBER=<path to ember> -DDIR=<this repository> -DOUT=<a folder for four small files> -P tests/same_bytes.cmake
set(WAV   "${DIR}/samples/speech.wav")
set(MODEL "${DIR}/model/ember.e2m")
set(WANT_WAV     799f78ed4beb4de7ceae3a809262d4ce242394342ccd1d58cef7d49dbc2def46)
set(WANT_MESSAGE fba18ba3411f8bf2f0da4a2e245c3068c58658717d1d7fba79bff3badcff89fe)   # 248 bytes in 2 radio packets
set(WANT_SOUND   f9198f5eff4e1cfc3349600a4af9777128c1f74236bd50d335d401f510d77e38)   # 5.84 s
# the same in radio packets of 0.2 s, and what the receiver makes of it when every second one never comes
set(WANT_SMALL   d213bebd377bbef83a2e8c7bee0c7de10c2c68e533f4ccf05870b6d1a32f1e06)   # 356 bytes in 30 radio packets
set(WANT_HOLES   7dee1f9759f58bc0308caab7849cc9d3de002ed654464ebdbad16972221b9141)   # 5.80 s, 14 holes bridged

file(SHA256 "${WAV}" got)
if(NOT got STREQUAL WANT_WAV)
  message(FATAL_ERROR "samples/speech.wav is not the file this test was made with")
endif()

execute_process(COMMAND "${EMBER}" encode "${WAV}" "${OUT}/same_bytes.ember" --model "${MODEL}" RESULT_VARIABLE r)
if(r)
  message(FATAL_ERROR "ember encode failed")
endif()
file(SHA256 "${OUT}/same_bytes.ember" got)
if(NOT got STREQUAL WANT_MESSAGE)
  message(FATAL_ERROR "The encoder gives other bytes than the reference build. Was it compiled with -ffp-contract=off and without -ffast-math?")
endif()

execute_process(COMMAND "${EMBER}" decode "${OUT}/same_bytes.ember" "${OUT}/same_bytes.wav" --model "${MODEL}" RESULT_VARIABLE r)
if(r)
  message(FATAL_ERROR "ember decode failed")
endif()
file(SHA256 "${OUT}/same_bytes.wav" got)
if(NOT got STREQUAL WANT_SOUND)
  message(FATAL_ERROR "The decoder gives other samples than the reference build. Was it compiled with -ffp-contract=off and without -ffast-math?")
endif()

execute_process(COMMAND "${EMBER}" encode "${WAV}" "${OUT}/same_bytes_small.ember" --per 5 --model "${MODEL}" RESULT_VARIABLE r)
if(r)
  message(FATAL_ERROR "ember encode --per 5 failed")
endif()
file(SHA256 "${OUT}/same_bytes_small.ember" got)
if(NOT got STREQUAL WANT_SMALL)
  message(FATAL_ERROR "With small radio packets the encoder gives other bytes than the reference build.")
endif()
execute_process(COMMAND "${EMBER}" decode "${OUT}/same_bytes_small.ember" "${OUT}/same_bytes_holes.wav" --drop 1,3,5,7,9,11,13,15,17,19,21,23,25,27,29 --model "${MODEL}" RESULT_VARIABLE r)
if(r)
  message(FATAL_ERROR "ember decode --drop failed")
endif()
file(SHA256 "${OUT}/same_bytes_holes.wav" got)
if(NOT got STREQUAL WANT_HOLES)
  message(FATAL_ERROR "With radio packets missing the decoder gives other samples than the reference build.")
endif()
message(STATUS "same bytes, same samples")
