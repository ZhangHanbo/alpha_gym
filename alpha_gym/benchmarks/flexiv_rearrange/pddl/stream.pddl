(define (stream dual-flexiv-tabletop-rearrangement)
  (:stream sample-grasp
    :inputs (?a ?o)
    :domain (assigned ?o ?a)
    :outputs (?g)
    :certified (grasp ?a ?o ?g))

  (:stream inverse-kinematics-pick
    :inputs (?a ?o ?g)
    :domain (grasp ?a ?o ?g)
    :outputs (?q)
    :certified (pick-ik ?a ?o ?g ?q))

  (:stream plan-free-motion
    :inputs (?a ?o ?g ?q)
    :domain (pick-ik ?a ?o ?g ?q)
    :outputs (?t)
    :certified (free-motion ?a ?q ?t))

  (:stream sample-placement
    :inputs (?o ?c)
    :domain (compatible ?o ?c)
    :outputs (?p)
    :certified (placement ?o ?c ?p))

  (:stream inverse-kinematics-place
    :inputs (?a ?o ?c ?p)
    :domain (and (assigned ?o ?a) (placement ?o ?c ?p))
    :outputs (?q)
    :certified (place-ik ?a ?o ?c ?p ?q))

  (:stream plan-holding-motion
    :inputs (?a ?o ?g ?c ?p ?q)
    :domain (and (grasp ?a ?o ?g) (placement ?o ?c ?p)
                 (place-ik ?a ?o ?c ?p ?q))
    :outputs (?t)
    :certified (holding-motion ?a ?o ?g ?c ?p ?q ?t))

  (:stream plan-open-motion
    :inputs (?a ?c)
    :domain (and (arm ?a) (openable ?c))
    :outputs (?t)
    :certified (open-motion ?a ?c ?t))

  (:stream plan-close-motion
    :inputs (?a ?c)
    :domain (and (arm ?a) (openable ?c))
    :outputs (?t)
    :certified (close-motion ?a ?c ?t))
)
