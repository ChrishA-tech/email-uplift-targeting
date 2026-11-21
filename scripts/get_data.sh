#!/usr/bin/env bash
# Hillstrom MineThatData E-Mail Analytics challenge (2008). Expected SHA-256 below (as published by libuplift).
set -e
mkdir -p data
[ -f data/hillstrom.csv ] || curl -fsSL -o data/hillstrom.csv \
  "http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv"
echo "0e5893329d8b93cefecc571777672028290ab69865718020c78c7284f291aece  data/hillstrom.csv" | sha256sum -c -
