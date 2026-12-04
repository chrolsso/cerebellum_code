$D="nighres" #which container to run
#what to do inside the container can be written below set -euo pipefail
#we could also do this by running oc exec deployment/$D -- bash /path/to/sh-script
#PYTHONPATH=~/ants_pin python3 2a_fastsurfer_synthseg_acapulco_cerebellum.py
#PYTHONPATH=~/ants_pin python3 2_coregistration-mni-all-plusatlas_synthsegonly.py

$script=@'
set -euo pipefail
cd ../cerebellar-cortex-CO26
echo "inside script"
sh ../nighresstartupcommands.sh
echo "inside script2"

PYTHONPATH=~/ants_pin python3 6_qc_autoindex.py

echo "inside script3"
'@ -replace "`r",""

try {
    oc scale deployment/$D --replicas=1 #scale it up
    oc rollout status deployment/$D --timeout=600s
    if ($LASTEXITCODE) {throw "pod did not start"}
    for ($i = 0; $i -lt 30; $i++) { #This loop ensures that the container REALLY is up and running before we execute our scripts
        oc exec deployment/$D -- true 2>$null
        if ($LASTEXITCODE -eq 0) { break }
        Start-Sleep 5
    }

    $script | oc exec -i deployment/$D -- bash -s #exectue the script
    #Alternatively: oc exec deployment/$D -- bash /path/to/sh-script
    if ($LASTEXITCODE) {throw "script failed"}


}
finally {
    oc scale deployment/$D --replicas=0 #scale it down

}